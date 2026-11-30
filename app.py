```python
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3, os, math, json, pickle, hashlib
from pathlib import Path
from datetime import date, timedelta, datetime, timezone
import requests

ROOT=Path(__file__).parent
DB=ROOT/"hunter.db"
MODEL_DIR=ROOT/"models"
MODEL_DIR.mkdir(exist_ok=True)
CACHE_DIR=ROOT/"api_cache"
CACHE_DIR.mkdir(exist_ok=True)
BASE="https://v3.football.api-sports.io"
st.set_page_config(page_title="ОХОТНИК ЗА ПРОГНОЗАМИ",page_icon="🐺",layout="wide")

st.markdown("""
<style>
.stApp {background:radial-gradient(circle at 85% 0%,#19304a 0%,#0b1220 48%,#080d17 100%);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#13233a,#0b1220);border-right:1px solid #2b405d;}
.block-container{padding-top:2rem;max-width:1500px;}
h1,h2,h3{letter-spacing:-.025em;}
div.stButton>button,div.stDownloadButton>button{min-height:3.2rem;padding:.6rem 1.2rem;border-radius:12px;font-weight:750;border:1px solid #3b82f6;}
div.stButton>button[kind="primary"]{background:linear-gradient(100deg,#16a34a,#0d9488);border:0;color:white;}
div.stButton>button:hover,div.stDownloadButton>button:hover{transform:translateY(-1px);border-color:#22c55e;}
div[data-testid="stMetric"]{background:linear-gradient(145deg,#14243a,#101a2b);border:1px solid #293b55;padding:1rem;border-radius:16px;}
div[data-testid="stAlert"]{border-radius:14px;}
div[data-testid="stDataFrame"]{border:1px solid #293b55;border-radius:12px;overflow:hidden;}
</style>
""",unsafe_allow_html=True)

def db():
    conn = sqlite3.connect(DB, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, fixture_id INTEGER,
        match_name TEXT, market TEXT, selection TEXT, probability REAL, odds REAL,
        edge REAL, ev REAL, result TEXT DEFAULT 'Ожидает')""")
        c.execute("""CREATE TABLE IF NOT EXISTS api_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, endpoint TEXT, status TEXT, requests_left TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS model_runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, league INTEGER, season INTEGER,
        samples INTEGER, accuracy REAL, logloss REAL, model_file TEXT)""")
init_db()

def get_key():
    p=ROOT/".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("API_FOOTBALL_KEY="): return line.split("=",1)[1].strip()
    return os.getenv("API_FOOTBALL_KEY","")

def api(endpoint,params=None,key=None):
    if not key:return None,"Нет API-ключа. Добавь его в разделе «Настройки и API»."
    params=params or {}
    key_id=hashlib.sha256(key.strip().encode("utf-8")).hexdigest()[:12]
    identity=endpoint+"|"+json.dumps(params,sort_keys=True,ensure_ascii=False)+"|"+key_id
    cache_path=CACHE_DIR/(hashlib.sha256(identity.encode("utf-8")).hexdigest()+".json")
    if endpoint=="/status":ttl=60
    elif endpoint in ("/leagues","/teams/seasons"):ttl=86400
    elif endpoint=="/fixtures" and "ids" in params:ttl=86400
    elif endpoint=="/fixtures" and "league" in params:ttl=900
    elif endpoint=="/fixtures":ttl=300
    else:ttl=3600
    try:
        if cache_path.exists():
            cached=json.loads(cache_path.read_text(encoding="utf-8"))
            age=(datetime.now(timezone.utc)-datetime.fromisoformat(cached["saved_at"])).total_seconds()
            if age<=ttl:
                cached["data"]["cached"]=True
                return cached["data"],None
        r=requests.get(BASE+endpoint,headers={"x-apisports-key":key.strip()},params=params,timeout=35)
        if r.status_code==401:return None,"401 — ключ неверный или не активирован."
        if r.status_code==403:return None,"403 — тариф не разрешает этот запрос."
        if r.status_code==429:return None,"429 — дневной лимит запросов исчерпан."
        r.raise_for_status()
        j=r.json()
        if j.get("errors"):return None,f"API {endpoint} ответил ошибкой: {j['errors']}"
        data={"items":j.get("response",[]),"left":r.headers.get("x-ratelimit-requests-remaining","н/д"),
              "limit":r.headers.get("x-ratelimit-requests-limit","н/д"),
              "results":j.get("results",0),"paging":j.get("paging",{}),"cached":False}
        cache_path.write_text(json.dumps({"saved_at":datetime.now(timezone.utc).isoformat(),"data":data},
                                         ensure_ascii=False),encoding="utf-8")
        with db() as c:
            c.execute("INSERT INTO api_log(created_at,endpoint,status,requests_left) VALUES(?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(),endpoint,"OK",str(data["left"])))
        return data,None
    except requests.RequestException as e:return None,f"Сетевая ошибка: {e}"
    except (ValueError,KeyError):return None,"API вернул некорректный ответ."

def account_status(key):
    data,err=api("/status",{},key)
    if err:return None,err
    payload=data["items"] if isinstance(data["items"],dict) else {}
    return payload,None

def poisson_probs(lh,la,maxg=10):
    def pm(l):
        vals=[math.exp(-l)]
        for k in range(1,maxg+1):vals.append(vals[-1]*l/k)
        return vals
    ph,pa=pm(lh),pm(la)
    p={"Победа хозяев":0.,"Ничья":0.,"Победа гостей":0.,"ТБ 1.5":0.,"ТБ 2.5":0.,"ТБ 3.5":0.,
       "Обе забьют — да":0.,"Обе забьют — нет":0.}
    for h,x in enumerate(ph):
        for a,y in enumerate(pa):
            q=x*y
            if h>a:p["Победа хозяев"]+=q
            elif h==a:p["Ничья"]+=q
            else:p["Победа гостей"]+=q
            if h+a>=2:p["ТБ 1.5"]+=q
            if h+a>=3:p["ТБ 2.5"]+=q
            if h+a>=4:p["ТБ 3.5"]+=q
            if h>0 and a>0:p["Обе забьют — да"]+=q
    p["Обе забьют — нет"]=1-p["Обе забьют — да"]
    p["ТМ 1.5"]=1-p["ТБ 1.5"];p["ТМ 2.5"]=1-p["ТБ 2.5"];p["ТМ 3.5"]=1-p["ТБ 3.5"]
    return p

def _numeric_stat(stat_list, stat_name):
    for item in stat_list or []:
        if str(item.get("type","")).strip().lower()==stat_name.lower():
            value=item.get("value")
            if value is None:return None
            try:
                if isinstance(value,str):value=value.replace("%","").strip()
                return float(value)
            except (TypeError,ValueError):return None
    return None

def extract_recent(team_id,key,n=10,until=None,season=None):
    end_date=until or date.today()
    target_year=int(season or end_date.year)
    season_data,season_err=api("/teams/seasons",{"team":int(team_id)},key)
    if season_err:
        candidates=list(range(target_year,max(2000,target_year-5),-1))
        diagnostic=[f"Список сезонов команды недоступен: {season_err}"]
    else:
        raw=season_data["items"]
        if isinstance(raw,dict):raw=raw.get("seasons",[])
        candidates=sorted({int(v) for v in raw if str(v).isdigit() and int(v)<=target_year},reverse=True)
        diagnostic=[]
        if not candidates:
            candidates=list(range(target_year,max(2000,target_year-5),-1))
            diagnostic.append("API не вернул список сезонов; использован перебор последних лет.")
    candidates=candidates[:6]
    collected={}
    for yr in candidates:
        params={"team":int(team_id),"season":int(yr),"from":f"{yr}-01-01",
                "to":end_date.isoformat(),"timezone":"Europe/London"}
        data,err=api("/fixtures",params,key)
        if err:
            diagnostic.append(f"{yr}: {err}")
            continue
        for item in data["items"]:
            f=item.get("fixture",{});t=item.get("teams",{});g=item.get("goals",{})
            if f.get("status",{}).get("short") not in ("FT","AET","PEN"):continue
            md=f.get("date","")[:10]
            if not md or md>end_date.isoformat():continue
            h,a=t.get("home",{}),t.get("away",{})
            gh,ga=g.get("home"),g.get("away")
            if gh is None or ga is None:continue
            is_home=h.get("id")==int(team_id)
            gf,against=(gh,ga) if is_home else (ga,gh)
            collected[str(f.get("id"))]={"date":md,"is_home":is_home,"gf":gf,"ga":against,
              "points":3 if gf>against else 1 if gf==against else 0,
              "result":"В" if gf>against else "Н" if gf==ga else "П",
              "opponent":a.get("name") if is_home else h.get("name"),
              "fixture_id":f.get("id"),"season":yr}
        if len(collected)>=int(n):break
    frame=pd.DataFrame(list(collected.values()))
    if frame.empty:
        return None,(f"Не удалось получить историю команды {team_id}. Проверены сезоны {candidates}. "
                     + " | ".join(diagnostic[-4:]))
    frame=frame.sort_values("date").tail(int(n)).reset_index(drop=True)
    frame.attrs["seasons_used"]=sorted(frame["season"].dropna().unique().tolist())
    latest=date.fromisoformat(str(frame["date"].max()))
    frame.attrs["freshness_days"]=(end_date-latest).days
    frame.attrs["diagnostic"]=diagnostic
    return frame,None

def summary_form(df):
    if df is None or df.empty:return None
    home=df[df.is_home==True];away=df[df.is_home==False]
    return {
      "games":len(df),"gf":float(df.gf.mean()),"ga":float(df.ga.mean()),
      "points":float(df.points.mean()),"winrate":float((df.points==3).mean()),
      "home_gf":float(home.gf.mean()) if len(home) else float(df.gf.mean()),
      "home_ga":float(home.ga.mean()) if len(home) else float(df.ga.mean()),
      "away_gf":float(away.gf.mean()) if len(away) else float(df.gf.mean()),
      "away_ga":float(away.ga.mean()) if len(away) else float(df.ga.mean()),
      "home_n":len(home),"away_n":len(away)
    }

FEATURES=["h_gf","h_ga","h_pts","h_win","a_gf","a_ga","a_pts","a_win",
          "h_home_gf","h_home_ga","a_away_gf","a_away_ga","goal_diff_form"]

def feature_row(h,a):
    return [h["gf"],h["ga"],h["points"],h["winrate"],a["gf"],a["ga"],a["points"],a["winrate"],
            h["home_gf"],h["home_ga"],a["away_gf"],a["away_ga"],
            (h["gf"]-h["ga"])-(a["gf"]-a["ga"])]

def make_training(fixtures,min_prior=3):
    histories={}
    X=[];y=[];yh=[];ya=[]
    games=sorted(fixtures,key=lambda z:z.get("fixture",{}).get("date",""))
    groups={}
    for item in games:
        day=item.get("fixture",{}).get("date","")[:10]
        groups.setdefault(day,[]).append(item)
    for day,day_games in groups.items():
        additions=[]
        for item in day_games:
            f=item.get("fixture",{});t=item.get("teams",{});g=item.get("goals",{})
            hs=t.get("home",{});aw=t.get("away",{})
            hid,aid=hs.get("id"),aw.get("id")
            gh,ga=g.get("home"),g.get("away")
            if not hid or not aid or gh is None or ga is None:continue
            hh=histories.get(hid,[]);ah=histories.get(aid,[])
            if len(hh)>=min_prior and len(ah)>=min_prior:
                X.append(feature_row(summary_form(pd.DataFrame(hh)),summary_form(pd.DataFrame(ah))))
                y.append(0 if gh>ga else 1 if gh==ga else 2)
                yh.append(gh);ya.append(ga)
            additions.append((hid,aid,gh,ga))
        for hid,aid,gh,ga in additions:
            for team_id,is_home,gf,against in ((hid,True,gh,ga),(aid,False,ga,gh)):
                histories.setdefault(team_id,[]).append({"is_home":is_home,"gf":gf,"ga":against,
                    "points":3 if gf>against else 1 if gf==against else 0})
    return (np.asarray(X,dtype=float),np.asarray(y,dtype=int),
            np.asarray(yh,dtype=float),np.asarray(ya,dtype=float))

def train_league(league,season,years_count,key):
    league_data,league_err=api("/leagues",{"id":int(league)},key)
    if league_err:return None,f"Не удалось проверить сезоны лиги {league}: {league_err}"
    rows=league_data["items"]
    if not rows:return None,f"API не нашёл лигу с ID {league}."
    available=[]
    for row in rows:
        for item in row.get("seasons",[]):
            val=item.get("year") if isinstance(item,dict) else item
            if str(val).isdigit():available.append(int(val))
    candidates=sorted(set(v for v in available if v<=int(season)),reverse=True)
    if not candidates:candidates=list(range(int(season),int(season)-8,-1))
    all_fixtures=[];loaded=[];errors=[]
    for yr in candidates[:min(len(candidates),int(years_count)+4)]:
        data,err=api("/fixtures",{"league":int(league),"season":int(yr)},key)
        if err:errors.append(f"{yr}: {err}");continue
        loaded.append(yr);all_fixtures.extend(data["items"])
        if len(loaded)>=int(years_count):break
    unique={}
    for item in all_fixtures:
        fid=item.get("fixture",{}).get("id")
        if fid is not None:unique[str(fid)]=item
    if not unique:return None,"Не удалось получить доступные исторические сезоны. "+" | ".join(errors[-4:])
    X,y,yh,ya=make_training(list(unique.values()))
    if len(y)<60:
        return None,(f"После объединения сезонов {loaded} получено {len(y)} пригодных примеров; нужно минимум 60. "
                     "Увеличь глубину истории или выбери более крупную лигу. "
                     + ("Ошибки API: "+" | ".join(errors[-3:]) if errors else ""))
    from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,log_loss
    split=max(1,int(len(y)*.8))
    if len(y)-split<10:split=len(y)-10
    clf=RandomForestClassifier(n_estimators=450,max_depth=8,min_samples_leaf=4,
        class_weight="balanced_subsample",random_state=42,n_jobs=-1)
    clf.fit(X[:split],y[:split])
    pred=clf.predict(X[split:]);proba=clf.predict_proba(X[split:])
    aligned=np.zeros((len(pred),3))
    for i,c in enumerate(clf.classes_):aligned[:,int(c)]=proba[:,i]
    ytest=y[split:]
    acc=float(accuracy_score(ytest,pred))
    bal=float(balanced_accuracy_score(ytest,pred))
    macro=float(f1_score(ytest,pred,average="macro",zero_division=0))
    ll=float(log_loss(ytest,aligned,labels=[0,1,2]))
    majority=int(np.bincount(y[:split],minlength=3).argmax())
    baseline_acc=float(np.mean(ytest==majority))
    freq=np.bincount(y[:split],minlength=3).astype(float)+1.0
    baseline_probs=freq/freq.sum()
    baseline_ll=float(log_loss(ytest,np.tile(baseline_probs,(len(ytest),1)),labels=[0,1,2]))
    brier=float(np.mean(np.sum((aligned-np.eye(3)[ytest])**2,axis=1)))
    rh=RandomForestRegressor(n_estimators=350,max_depth=8,min_samples_leaf=4,random_state=43,n_jobs=-1)
    ra=RandomForestRegressor(n_estimators=350,max_depth=8,min_samples_leaf=4,random_state=44,n_jobs=-1)
    rh.fit(X[:split],yh[:split]);ra.fit(X[:split],ya[:split])
    newest=max(loaded);path=MODEL_DIR/f"league_{league}_{newest}_{len(loaded)}y.pkl"
    pack={"clf":clf,"rh":rh,"ra":ra,"features":FEATURES,"league":int(league),
      "season":newest,"season_to":newest,"seasons_used":loaded,"samples":len(y),
      "accuracy":acc,"balanced_accuracy":bal,"macro_f1":macro,"logloss":ll,
      "majority_accuracy":baseline_acc,"majority_logloss":baseline_ll,"brier":brier,
      "test_size":len(ytest),"train_size":split}
    with open(path,"wb") as f:pickle.dump(pack,f)
    with db() as c:
        c.execute("INSERT INTO model_runs(created_at,league,season,samples,accuracy,logloss,model_file) VALUES(?,?,?,?,?,?,?)",
          (datetime.now(timezone.utc).isoformat(),league,newest,len(y),acc,ll,path.name))
    return {"path":path,"samples":len(y),"accuracy":acc,"balanced_accuracy":bal,
      "macro_f1":macro,"logloss":ll,"majority_accuracy":baseline_acc,
      "majority_logloss":baseline_ll,"brier":brier,"test_size":len(ytest),
      "seasons":loaded,"skipped":errors,"feature_importance":
      sorted(zip(FEATURES,clf.feature_importances_),key=lambda z:z[1],reverse=True)},None

def load_model(league,season):
    candidates=[]
    for path in MODEL_DIR.glob(f"league_{int(league)}_*.pkl"):
        try:
            with open(path,"rb") as f:obj=pickle.load(f)
            saved=int(obj.get("season_to",obj.get("season",0)))
            if saved<=int(season):candidates.append((saved,obj))
        except Exception:continue
    return sorted(candidates,key=lambda x:x[0],reverse=True)[0][1] if candidates else None

def _league_season(league_id,key):
    data,err=api("/leagues",{"id":int(league_id)},key)
    if err:return None,err
    if not data["items"]:return None,"API не вернул сведения о лиге."
    row=data["items"][0];seasons=row.get("seasons",[]);today=date.today()
    selected=next((x for x in seasons if isinstance(x,dict) and x.get("current")),None)
    if selected is None:
        active=[]
        for x in seasons:
            try:
                if date.fromisoformat(x.get("start","1900-01-01"))<=today<=date.fromisoformat(x.get("end","1900-01-01")):
                    active.append(x)
            except Exception:pass
        if active:selected=active[-1]
    if selected is None:
        valid=[x for x in seasons if isinstance(x,dict) and str(x.get("year","")).isdigit()
               and int(x["year"])<=today.year]
        if not valid:return None,"Не удалось определить действующий сезон."
        selected=max(valid,key=lambda x:int(x["year"]))
    return {"season":int(selected["year"]),"coverage":selected.get("coverage",{}),
            "name":row.get("league",{}).get("name",row.get("name",""))},None

def _fixture_date(item):
    raw=item.get("fixture",{}).get("date","")
    try:return datetime.fromisoformat(raw.replace("Z","+00:00")).date()
    except Exception:return None

def _fixture_state(item):
    return item.get("fixture",{}).get("status",{}).get("short","")

MAIN_LEAGUES=[
 {"id":39,"name":"Англия · Премьер-лига","flag":"🏴"},
 {"id":140,"name":"Испания · Ла Лига","flag":"🇪🇸"},
 {"id":78,"name":"Германия · Бундеслига","flag":"🇩🇪"},
 {"id":135,"name":"Италия · Серия А","flag":"🇮🇹"},
 {"id":61,"name":"Франция · Лига 1","flag":"🇫🇷"},
 {"id":94,"name":"Португалия · Примейра","flag":"🇵🇹"},
 {"id":88,"name":"Нидерланды · Эредивизи","flag":"🇳🇱"},
 {"id":2,"name":"Лига чемпионов УЕФА","flag":"🏆"},
 {"id":3,"name":"Лига Европы УЕФА","flag":"🌍"},
 {"id":71,"name":"Бразилия · Серия А","flag":"🇧🇷"},
 {"id":253,"name":"США · МЛС","flag":"🇺🇸"},
]

def team_history_from_season(fixtures,team_id,before_date,n=10):
    rows=[]
    for item in fixtures:
        day=_fixture_date(item)
        if day is None or day>=before_date or _fixture_state(item) not in ("FT","AET","PEN"):continue
        teams=item.get("teams",{});goals=item.get("goals",{})
        home,away=teams.get("home",{}),teams.get("away",{})
        gh,ga=goals.get("home"),goals.get("away")
        if gh is None or ga is None:continue
        if int(home.get("id",-1))==int(team_id):gf,against,is_home,opponent=gh,ga,True,away.get("name")
        elif int(away.get("id",-1))==int(team_id):gf,against,is_home,opponent=ga,gh,False,home.get("name")
        else:continue
        rows.append({"date":day.isoformat(),"is_home":is_home,"gf":gf,"ga":against,
            "points":3 if gf>against else 1 if gf==against else 0,
            "opponent":opponent,"fixture_id":item.get("fixture",{}).get("id")})
    if not rows:
        return pd.DataFrame(columns=["date","is_home","gf","ga","points","opponent","fixture_id"])
    return pd.DataFrame(rows).sort_values("date").tail(int(n)).reset_index(drop=True)

def _detail_batches(fixture_ids,key,max_batches=8):
    ids=sorted({int(x) for x in fixture_ids if x})
    details={};errors=[];calls=0
    for i in range(0,min(len(ids),max_batches*20),20):
        chunk=ids[i:i+20]
        data,err=api("/fixtures",{"ids":"-".join(map(str,chunk))},key);calls+=1
        if err:
            errors.append(err)
            break
        for item in data["items"]:
            fid=item.get("fixture",{}).get("id")
            if fid is not None:details[int(fid)]=item
    return details,errors,calls,len(ids)

def _embedded_team_stats(detail,team_id):
    for block in detail.get("statistics") or []:
        if int(block.get("team",{}).get("id",-1))==int(team_id):
            stats=block.get("statistics",[])
            return {"corners":_numeric_stat(stats,"Corner Kicks"),
                    "yellow":_numeric_stat(stats,"Yellow Cards"),
                    "red":_numeric_stat(stats,"Red Cards"),
                    "xg":_numeric_stat(stats,"Expected Goals")}
    return {}

def advanced_team_form(history,team_id,details):
    rows=[]
    for _,match in history.tail(5).iterrows():
        detail=details.get(int(match["fixture_id"])) if pd.notna(match["fixture_id"]) else None
        if not detail:continue
        own=_embedded_team_stats(detail,team_id)
        teams=detail.get("teams",{})
        opponent_id=next((teams.get(side,{}).get("id") for side in ("home","away")
                          if int(teams.get(side,{}).get("id",-1))!=int(team_id)),None)
        opp=_embedded_team_stats(detail,opponent_id) if opponent_id else {}
        rows.append({"corners_for":own.get("corners"),"corners_against":opp.get("corners"),
                     "cards_for":own.get("yellow"),"cards_against":opp.get("yellow"),
                     "xg_for":own.get("xg"),"xg_against":opp.get("xg")})
    return pd.DataFrame(rows)

def _mean_valid(df,col,min_count=3):
    if df is None or col not in df:return None
    values=pd.to_numeric(df[col],errors="coerce").dropna()
    return float(values.mean()) if len(values)>=min_count else None

def project_auxiliary_markets(home_stats,away_stats):
    result={}
    hc,hca=_mean_valid(home_stats,"corners_for"),_mean_valid(home_stats,"corners_against")
    ac,aca=_mean_valid(away_stats,"corners_for"),_mean_valid(away_stats,"corners_against")
    if None not in (hc,hca,ac,aca):
        mu=(hc+aca)/2+(ac+hca)/2
        result["Угловые"]={"Среднее всего":mu,"ТБ 7.5":poisson_over_probability(mu,7.5),
            "ТБ 8.5":poisson_over_probability(mu,8.5),"ТБ 9.5":poisson_over_probability(mu,9.5)}
    hy,hya=_mean_valid(home_stats,"cards_for"),_mean_valid(home_stats,"cards_against")
    ay,aya=_mean_valid(away_stats,"cards_for"),_mean_valid(away_stats,"cards_against")
    if None not in (hy,hya,ay,aya):
        mu=(hy+aya)/2+(ay+hya)/2
        result["Жёлтые карточки"]={"Среднее всего":mu,"ТБ 2.5":poisson_over_probability(mu,2.5),
            "ТБ 3.5":poisson_over_probability(mu,3.5),"ТБ 4.5":poisson_over_probability(mu,4.5)}
    hxg,hxa=_mean_valid(home_stats,"xg_for"),_mean_valid(home_stats,"xg_against")
    axg,axa=_mean_valid(away_stats,"xg_for"),_mean_valid(away_stats,"xg_against")
    if None not in (hxg,hxa,axg,axa):
        result["xG"]={"Хозяева":(hxg+axa)/2,"Гости":(axg+hxa)/2}
    return result

def summary_form(df):
    if df is None or df.empty:return None
    home=df[df.is_home==True];away=df[df.is_home==False]
    return {
      "games":len(df),"gf":float(df.gf.mean()),"ga":float(df.ga.mean()),
      "points":float(df.points.mean()),"winrate":float((df.points==3).mean()),
      "home_gf":float(home.gf.mean()) if len(home) else float(df.gf.mean()),
      "home_ga":float(home.ga.mean()) if len(home) else float(df.ga.mean()),
      "away_gf":float(away.gf.mean()) if len(away) else float(df.gf.mean()),
      "away_ga":float(away.ga.mean()) if len(away) else float(df.ga.mean()),
      "home_n":len(home),"away_n":len(away)
    }

def poisson_over_probability(mean,line,max_value=35):
    if mean<=0:return 0.0
    p0=math.exp(-mean)
    probs=[p0]
    for k in range(1,max_value+1):probs.append(probs[-1]*mean/k)
    threshold=int(math.floor(line))+1
    return float(sum(probs[threshold:])) if threshold<len(probs) else 0.0

def aggregate_player_form(team_ids,history_by_team,details):
    output=[]
    for tid in team_ids:
        hist=history_by_team.get(int(tid))
        if hist is None:continue
        acc={}
        for _,match in hist.tail(5).iterrows():
            detail=details.get(int(match["fixture_id"])) if pd.notna(match["fixture_id"]) else None
            if not detail:continue
            for team_block in detail.get("players") or []:
                if int(team_block.get("team",{}).get("id",-1))!=int(tid):continue
                for item in team_block.get("players",[]):
                    player=item.get("player",{});stats=(item.get("statistics") or [{}])[0];pid=player.get("id")
                    if pid is None:continue
                    row=acc.setdefault(int(pid),{"Команда":team_block.get("team",{}).get("name"),
                        "Игрок":player.get("name"),"Матчей":0,"Минуты":0,"Голы":0,"Ассисты":0,
                        "Удары":0,"В створ":0,"Жёлтые":0,"Рейтинги":[]})
                    gm=stats.get("games",{});go=stats.get("goals",{});sh=stats.get("shots",{});ca=stats.get("cards",{})
                    row["Матчей"]+=1;row["Минуты"]+=int(gm.get("minutes") or 0)
                    row["Голы"]+=int(go.get("total") or 0);row["Ассисты"]+=int(go.get("assists") or 0)
                    row["Удары"]+=int(sh.get("total") or 0);row["В створ"]+=int(sh.get("on") or 0)
                    row["Жёлтые"]+=int(ca.get("yellow") or 0)
                    try:
                        if gm.get("rating") is not None:row["Рейтинги"].append(float(gm["rating"]))
                    except (TypeError,ValueError):pass
        for row in acc.values():
            mins=row["Минуты"]
            row["Голы/90"]=row["Голы"]*90/mins if mins else 0
            row["Удары/90"]=row["Удары"]*90/mins if mins else 0
            row["Средний рейтинг"]=sum(row["Рейтинги"])/len(row["Рейтинги"]) if row["Рейтинги"] else None
            row.pop("Рейтинги",None);output.append(row)
    return pd.DataFrame(output).sort_values(["Команда","Минуты"],ascending=[True,False]) if output else pd.DataFrame()

def analyze_one_league_match(item,all_fixtures,league_id,season,details,threshold):
    fixture=item.get("fixture",{});teams=item.get("teams",{})
    home,away=teams.get("home",{}),teams.get("away",{})
    day=_fixture_date(item)
    if day is None:return {"error":"Не удалось прочитать дату матча."}
    hh=team_history_from_season(all_fixtures,home.get("id"),day,10)
    ah=team_history_from_season(all_fixtures,away.get("id"),day,10)
    label=f"{home.get('name')} — {away.get('name')}"
    if len(hh)<3 or len(ah)<3:
        return {"date":fixture.get("date",""),"match":label,"error":f"Мало истории: {len(hh)}/{len(ah)} матчей."}
    hs=summary_form(hh);ass=summary_form(ah);features=np.array([feature_row(hs,ass)])
    trained=load_model(league_id,season)
    if trained:
        raw=trained["clf"].predict_proba(features)[0];outcome={0:0.,1:0.,2:0.}
        for i,cl in enumerate(trained["clf"].classes_):outcome[int(cl)]=float(raw[i])
        lh=max(.1,float(trained["rh"].predict(features)[0]));la=max(.1,float(trained["ra"].predict(features)[0]))
        source="ИИ"
    else:
        outcome=None;lh=max(.15,(hs["home_gf"]+ass["away_ga"])/2)
        la=max(.15,(ass["away_gf"]+hs["home_ga"])/2);source="Форма"
    markets=poisson_probs(lh,la)
    if outcome:
        markets["Победа хозяев"],markets["Ничья"],markets["Победа гостей"]=outcome[0],outcome[1],outcome[2]
    hstats=advanced_team_form(hh,home.get("id"),details)
    astats=advanced_team_form(ah,away.get("id"),details)
    aux=project_auxiliary_markets(hstats,astats)
    
    selected_markets = []
    for m, p in markets.items():
        if p * 100 >= threshold:
            selected_markets.append(f"{m} ({p*100:.1f}%)")
            
    return {"date":fixture.get("date",""),"match":label,"fixture_id":fixture.get("id"),
        "home":home.get("name"),"away":away.get("name"),"markets":markets,
        "lambda_home":lh,"lambda_away":la,"source":source,
        "corners":aux.get("Угловые",{}).get("Среднее всего"),
        "corners_over85":aux.get("Угловые",{}).get("ТБ 8.5"),
        "cards":aux.get("Жёлтые карточки",{}).get("Среднее всего"),
        "cards_over35":aux.get("Жёлтые карточки",{}).get("ТБ 3.5"),
        "xg":aux.get("xG"),"history_home":len(hh),"history_away":len(ah),
        "selected_markets": ", ".join(selected_markets) if selected_markets else "Нет"
        }

def scan_league(league,days_ahead,key,threshold):
    with db() as con:before=con.execute("SELECT COUNT(*) FROM api_log").fetchone()[0]
    meta,err=_league_season(league["id"],key)
    if err:return None,err
    season=meta["season"]
    fixtures,err=api("/fixtures",{"league":int(league["id"]),"season":int(season)},key)
    if err:return None,f"Не удалось загрузить календарь сезона {season}: {err}"
    all_items=fixtures["items"]
    start=date.today();end=start+timedelta(days=int(days_ahead))
    upcoming=[item for item in all_items if _fixture_date(item) and start<=_fixture_date(item)<=end
              and _fixture_state(item) in ("NS","TBD")]
    if not upcoming:
        with db() as con:after=con.execute("SELECT COUNT(*) FROM api_log").fetchone()[0]
        return {"league":league,"season":season,"fixtures":[],"frame":pd.DataFrame(),
                "predictions":[],"player_form":pd.DataFrame(),"detail_errors":[],"detail_calls":0,"detail_ids":0,
                "detail_items":0,"api_calls":after-before,"days":days_ahead,"coverage":meta["coverage"],
                "message":f"В ближайшие {days_ahead} дней нет предстоящих матчей."},None

    history_by_team={};needed=set();team_ids=set()
    for item in upcoming:
        day=_fixture_date(item)
        for side in ("home","away"):
            team=item.get("teams",{}).get(side,{})
            tid=team.get("id")
            if not tid:continue
            tid=int(tid);team_ids.add(tid)
            hist=team_history_from_season(all_items,tid,day,10)
            history_by_team[tid]=hist
            needed.update(hist.tail(5)["fixture_id"].dropna().astype(int).tolist())

    details,detail_errors,detail_calls,total_ids=_detail_batches(needed,key,max_batches=8)
    preds=[analyze_one_league_match(item,all_items,league["id"],season,details,threshold) for item in upcoming]
    rows=[]
    for p in preds:
        if p.get("error"):
            rows.append({"Дата":p.get("date","")[:16],"Матч":p.get("match",""),"Состояние":p["error"]})
            continue
        m=p["markets"]
        rows.append({"Дата":p["date"][:16],"Матч":p["match"],
            "П1":m["Победа хозяев"]*100,"Х":m["Ничья"]*100,"П2":m["Победа гостей"]*100,
            "ТБ 2.5":m["ТБ 2.5"]*100,"ОЗ":m["Обе забьют — да"]*100,
            "Голы λ":f"{p['lambda_home']:.2f} : {p['lambda_away']:.2f}",
            "Угловые ср.":p["corners"] if p["corners"] is not None else "нет данных",
            "ТБ 8.5 угловых":p["corners_over85"] if p["corners_over85"] is not None else "нет данных",
            "ЖК ср.":p["cards"] if p["cards"] is not None else "нет данных",
            "ТБ 3.5 ЖК":p["cards_over35"] if p["cards_over35"] is not None else "нет данных",
            "xG":(f"{p['xg']['Хозяева']:.2f} : {p['xg']['Гости']:.2f}") if p["xg"] else "нет данных",
            "Лучшие рынки": p["selected_markets"],
            "Метод":p["source"]})
    player_form=aggregate_player_form(team_ids,history_by_team,details)
    with db() as con:after=con.execute("SELECT COUNT(*) FROM api_log").fetchone()[0]
    return {"league":league,"season":season,"fixtures":upcoming,"frame":pd.DataFrame(rows),
        "predictions":preds,"player_form":player_form,"detail_errors":detail_errors,
        "detail_calls":detail_calls,"detail_ids":total_ids,"detail_items":len(details),
        "api_calls":max(0,after-before),"days":days_ahead,
        "coverage":meta["coverage"],"message":None},None

def style_df(df, green_threshold=70.0):
    pc = ["П1", "Х", "П2", "ТБ 2.5", "ОЗ", "ТБ 8.5 угловых", "ТБ 3.5 ЖК"]
    format_dict = {col: "{:.1f}" for col in df.columns if col in pc}
    for col in df.columns:
        if col not in pc and not col in ["Дата", "Матч", "Голы λ", "xG", "Метод", "Лучшие рынки", "Состояние"]:
            try:
                format_dict[col] = "{:.1f}"
            except:
                pass
                
    s = df.style.format(format_dict, na_rep="—")
    
    def color_green(val):
        if isinstance(val, (int, float)) and val >= green_threshold:
            return "background-color: #c8f7c5; color: #000"
        return ""
        
    return s.map(color_green, subset=[c for c in pc if c in df.columns])

# ---------- ИНТЕРФЕЙС ----------
st.title("🎯 ОХОТНИК ЗА ПРОГНОЗАМИ")
st.caption("Интеллектуальная футбольная аналитика • Версия 1.1 • Русский интерфейс")

with st.sidebar:
    st.markdown("## 🎯 ОХОТНИК ЗА ПРОГНОЗАМИ")
    st.caption("МАССОВЫЙ АНАЛИЗ ЛИГ")
    active_tab = st.selectbox("ГЛАВНОЕ МЕНЮ",[
        "Панель охотника", "Календарь матчей", "Охота за прогнозами", "ИИ: обучение модели",
        "Разбор матча", "Журнал прогнозов", "Настройки и API"
    ])
    days_ahead = st.slider("Период, дней вперёд", 1, 7, 3)
    threshold = st.slider("Сохранять в журнал от, %", 50, 90, 70)
    st.caption("Зелёным выделяются вероятности от 70.0%")
    st.caption("Осталось запросов сегодня: " + str(st.session_state.get("remaining", "—")))

if active_tab=="Панель охотника":
    with db() as con:
        n=con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        pending=con.execute("SELECT COUNT(*) FROM predictions WHERE result='Ожидает'").fetchone()[0]
        runs=con.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0]
    st.markdown("## 🎯 Центр охоты")
    st.caption("Календарь, история команд, статистика и прогнозы по всем матчам периода.")
    a,b,c=st.columns(3)
    a.metric("Прогнозов в журнале",n);b.metric("Ожидают результата",pending);c.metric("Обучено моделей",runs)
    st.markdown("### 🏆 Основные лиги")
    selected_league=None
    cols=st.columns(4)
    for i,league in enumerate(MAIN_LEAGUES):
        if cols[i%4].button(f"{league['flag']}  {league['name']}",use_container_width=True,
                            key=f"scan_league_{league['id']}"):
            selected_league=league
    if selected_league:
        with st.spinner(f"Сканирование: {selected_league['name']}. Загружаем сезон и сводим статистику пакетами…"):
            result,err=scan_league(selected_league, days_ahead, key, threshold)
        if err:st.error(err)
        else:
            st.session_state["league_scan_result"]=result
            st.session_state["league_scan_time"]=datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    result=st.session_state.get("league_scan_result")
    if result:
        st.divider()
        st.markdown(f"## 📊 {result['league']['name']} · сезон {result['season']}")
        st.caption(f"Последнее сканирование: {st.session_state.get('league_scan_time','')} · горизонт: {result['days']} дней.")
        if not result["frame"].empty:
            st.dataframe(style_df(result["frame"], green_threshold=70.0), use_container_width=True, hide_index=True)
            if st.button("Сохранить все прогнозы в журнал",key="save_league_batch"):
                added=0
                with db() as con:
                    for p in result["predictions"]:
                        if p.get("error"):continue
                        for market,selection in [
                            ("П1",("Победа хозяев",p["markets"]["Победа хозяев"])),
                            ("Х",("Ничья",p["markets"]["Ничья"])),
                            ("П2",("Победа гостей",p["markets"]["Победа гостей"])),
                            ("ТБ 2.5",("ТБ 2.5",p["markets"]["ТБ 2.5"])),
                            ("Обе забьют",("Обе забьют — да",p["markets"]["Обе забьют — да"]))
                        ]:
                            exists=con.execute("SELECT 1 FROM predictions WHERE fixture_id=? AND market=? LIMIT 1",
                                               (int(p["fixture_id"]),market)).fetchone()
                            if exists:continue
                            if selection[1] * 100 >= threshold:
                                con.execute("""INSERT INTO predictions(created_at,fixture_id,match_name,market,selection,probability,odds,edge,ev,result)
                                    VALUES(?,?,?,?,?,?,?,?,?,'Ожидает')""",
                                    (datetime.now(timezone.utc).isoformat(),int(p["fixture_id"]),p["match"],market,
                                     selection[0],selection[1],None,None,None))
                                added+=1
                st.success(f"Сохранено записей рынков: {added}.")

elif active_tab=="ИИ: обучение модели":
    st.subheader("Обучение ИИ и проверка качества")
    x,y,z=st.columns(3)
    league=x.number_input("ID лиги",1,99999,39)
    season=y.number_input("Последний сезон",2000,2100,datetime.now().year)
    years=z.selectbox("Глубина истории",[2,3,4,5],index=3)
    if st.button("Обучить и проверить модель",type="primary"):
        with st.spinner("Загружаем данные и обучаем модели…"):
            result,err=train_league(int(league),int(season),int(years),key)
        if err:st.error(err)
        else:
            st.success(f"Готово. Сезоны: {', '.join(map(str,result['seasons']))}. Выборка: {result['samples']} матчей.")

elif active_tab=="Журнал прогнозов":
    with db() as con:df=pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC",con)
    if df.empty:st.info("Журнал пока пуст.")
    else:
        st.dataframe(df,use_container_width=True,hide_index=True)
        pid=st.selectbox("ID прогноза",df.id.tolist());res=st.selectbox("Результат",["Ожидает","Выиграл","Проиграл","Возврат"])
        if st.button("Обновить результат"):
            with db() as con:con.execute("UPDATE predictions SET result=? WHERE id=?",(res,int(pid)))
            st.rerun()

elif active_tab=="Настройки и API":
    st.subheader("Настройки и API")
    k=st.text_input("API-ключ",value=key,type="password")
    if st.button("Сохранить API-ключ"):
        (ROOT/".env").write_text("API_FOOTBALL_KEY="+k.strip()+"\n",encoding="utf-8")
        st.success("Ключ сохранён lokalno.")