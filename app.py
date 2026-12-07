from pathlib import Path
from datetime import date
import html
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).with_name("event_tasks.csv")
LABELS = ["High", "Medium", "Low"]
st.set_page_config(page_title="EventManager AI", page_icon="📋", layout="wide")

st.markdown("""
<style>
.stApp,[data-testid="stAppViewContainer"]{background:#f3f6fa;color:#17263b}
[data-testid="stHeader"]{background:rgba(243,246,250,.95)}
[data-testid="stSidebar"]{background:#10243a}
[data-testid="stSidebar"] *{color:#f4f7fb!important}
[data-testid="stSidebar"] input,[data-testid="stSidebar"] textarea{background:#fff!important;color:#17263b!important}
[data-testid="stSidebar"] [data-baseweb="select"] *{color:#17263b!important}
h1,h2,h3,h4{color:#17263b!important}
p,li,label,.stMarkdown,[data-testid="stCaptionContainer"]{color:#35465c}
[data-testid="stMetric"]{background:#fff;border:1px solid #e1e8f0;border-radius:15px;padding:15px;box-shadow:0 3px 12px #13263b0b}
[data-testid="stMetricLabel"]{color:#5a6c82!important}
[data-testid="stMetricValue"]{color:#17263b!important}
.stTextInput input,.stTextArea textarea,.stNumberInput input{background:#fff!important;color:#17263b!important;border:1px solid #cbd6e2!important;border-radius:9px!important}
div[data-baseweb="select"]>div{background:#fff!important;color:#17263b!important;border-color:#cbd6e2!important}
.stButton>button,.stDownloadButton>button{background:#087e8b;color:#fff!important;border:0;border-radius:9px;font-weight:650}
.stButton>button:hover,.stDownloadButton>button:hover{background:#066875;color:#fff!important}
.stTabs [data-baseweb="tab"]{color:#35465c!important;font-weight:650}
.stTabs [aria-selected="true"]{color:#087e8b!important}
[data-testid="stDataFrame"]{background:#fff;border-radius:12px}
.hero{background:linear-gradient(115deg,#10243a,#174b61 65%,#087e8b);padding:28px 30px;border-radius:18px;margin-bottom:22px}
.hero h1{color:#fff!important;margin:0 0 6px;font-size:2.1rem}
.hero p{color:#e6f2f5!important;margin:0}
.kicker{color:#087e8b;font-weight:750;letter-spacing:.09em;text-transform:uppercase;font-size:.74rem}
.taskcard{background:#fff;border:1px solid #e1e8f0;border-left:5px solid #087e8b;border-radius:12px;padding:15px 17px;margin:8px 0}
.muted{color:#65758a!important;font-size:.88rem}
.high{color:#992b2b;background:#fde8e8;padding:4px 9px;border-radius:20px;font-weight:700}
.medium{color:#805400;background:#fff2d5;padding:4px 9px;border-radius:20px;font-weight:700}
.low{color:#17633b;background:#e2f5e9;padding:4px 9px;border-radius:20px;font-weight:700}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not DATA.exists(): return None
    d = pd.read_csv(DATA)
    needed = {"task","event_type","days_until_event","priority"}
    if not needed.issubset(d.columns): return None
    d = d.dropna(subset=list(needed)).copy()
    d["task"] = d["task"].astype(str)
    d["event_type"] = d["event_type"].astype(str)
    d["days_until_event"] = pd.to_numeric(d["days_until_event"], errors="coerce")
    return d.dropna(subset=["days_until_event"])

@st.cache_resource
def build_model(fingerprint):
    d = load_data()
    X = d[["task","event_type","days_until_event"]]
    y = d["priority"].astype(str)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prep = ColumnTransformer([
        ("words",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),"task"),
        ("chars",TfidfVectorizer(analyzer="char",ngram_range=(3,5)),"task"),
        ("event",OneHotEncoder(handle_unknown="ignore"),["event_type"]),
        ("days",StandardScaler(),["days_until_event"])
    ])
    pipe = Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42))])
    pipe.fit(Xtr,ytr)
    pred = pipe.predict(Xte)
    rep = classification_report(yte,pred,labels=LABELS,output_dict=True,zero_division=0)
    return pipe,accuracy_score(yte,pred),rep,confusion_matrix(yte,pred,labels=LABELS),len(Xtr),len(Xte)

def reasons(task,days):
    out=[]
    urgent=["urgent","broken","missing","fix","repair","resolve","safety","emergency","incorrect","confirm","finalize","replace"]
    if days<=1: out.append("The event is today or tomorrow.")
    elif days<=4: out.append("The event is coming up soon.")
    if any(w in task.lower() for w in urgent): out.append("The wording includes terms often linked with time-sensitive work.")
    if not out: out.append("The model considered task wording, event type, and time remaining.")
    return out

def sort_notes(text):
    lines=[x.strip(" •-\t") for x in text.splitlines() if x.strip()]
    groups={"Completed / progress":[],"Needs attention":[],"Next steps":[]}
    for line in lines:
        low=line.lower()
        if any(w in low for w in ["done","completed","finished","ready","delivered","set up"]): groups["Completed / progress"].append(line)
        elif any(w in low for w in ["issue","late","missing","broken","problem","delay","not working","need help"]): groups["Needs attention"].append(line)
        else: groups["Next steps"].append(line)
    return groups

d=load_data()
if d is None:
    st.error("Could not read event_tasks.csv. Keep it beside app.py.")
    st.stop()
model,accuracy,report,matrix,train_n,test_n=build_model(str(pd.util.hash_pandas_object(d,index=True).sum()))

with st.sidebar:
    st.markdown("## 📋 EventManager AI")
    st.caption("Event center operations assistant")
    st.markdown("---")
    st.markdown("**Workspace**")
    st.write("Plan tasks, review priorities, and prepare daily updates.")
    st.markdown("---")
    st.caption("School prototype")
    st.caption("Fictional sample data")
    st.caption("No paid API required")

st.markdown('<div class="hero"><div class="kicker" style="color:#a8e9e5">EVENT OPERATIONS WORKSPACE</div><h1>Run smoother events.</h1><p>Organize responsibilities, spot urgent work, and keep your team on track.</p></div>',unsafe_allow_html=True)
a,b,c,e=st.columns(4)
a.metric("Sample tasks",len(d))
b.metric("High-priority examples",int((d.priority=="High").sum()))
c.metric("Held-out test accuracy",f"{accuracy:.0%}")
e.metric("Test examples",test_n)

home,planner,report_tab,model_tab=st.tabs(["🏠 Overview","🗂️ Task planner","📝 Daily report","🧠 AI model"])
with home:
    st.markdown('<div class="kicker">AT A GLANCE</div>',unsafe_allow_html=True)
    st.subheader("Operations overview")
    left,right=st.columns(2)
    with left:
        st.markdown("**Priority mix in sample data**")
        counts=d.priority.value_counts().reindex(LABELS,fill_value=0)
        st.bar_chart(pd.DataFrame({"Tasks":counts.values},index=counts.index),horizontal=True)
    with right:
        st.markdown("**What this workspace helps with**")
        st.markdown("- Suggest a priority for a new task.\n- Consider event type and time remaining.\n- Save tasks to a simple task board.\n- Organize shift notes into a daily report.")
        st.info("Use the Task planner to try your own example.")
    st.markdown("---")
    st.markdown("**Example tasks from the training data**")
    st.dataframe(d.sample(5,random_state=12),use_container_width=True,hide_index=True)

with planner:
    st.markdown('<div class="kicker">PLAN THE WORK</div>',unsafe_allow_html=True)
    st.subheader("Add and prioritize a task")
    with st.form("task_form"):
        task=st.text_input("Task description",placeholder="Example: Confirm catering numbers with the client")
        x,y=st.columns(2)
        with x: event=st.selectbox("Event type",sorted(d.event_type.unique()))
        with y: days=st.number_input("Days until event",0,365,3)
        submit=st.form_submit_button("Analyze task")
    if submit:
        if not task.strip(): st.warning("Enter a task description first.")
        else:
            row=pd.DataFrame([{"task":task.strip(),"event_type":event,"days_until_event":float(days)}])
            scores=model.predict_proba(row)[0]
            classes=list(model.named_steps["model"].classes_)
            st.session_state["prediction"]={"task":task.strip(),"event":event,"days":int(days),"priority":str(model.predict(row)[0]),"scores":dict(zip(classes,[float(v) for v in scores]))}
    result=st.session_state.get("prediction")
    if result:
        safe=html.escape(result["task"])
        st.markdown(f'<div class="taskcard"><span class="{result["priority"].lower()}">{result["priority"]} priority</span><h3 style="color:#17263b!important;margin:12px 0 4px">{safe}</h3><div class="muted">{html.escape(result["event"])} · {result["days"]} day(s) until event</div></div>',unsafe_allow_html=True)
        st.caption("Model scores are estimates from this small sample dataset, not guarantees.")
        st.dataframe(pd.DataFrame({"Priority":list(result["scores"]),"Model score":[f'{v:.1%}' for v in result["scores"].values()]}),use_container_width=True,hide_index=True)
        st.markdown("**Helpful context**")
        for r in reasons(result["task"],result["days"]): st.write("• "+r)
        if st.button("＋ Add this task to my board",key="add"):
            board=st.session_state.get("board",[])
            board.append({"task":result["task"],"event_type":result["event"],"days_until_event":result["days"],"priority":result["priority"]})
            st.session_state["board"]=board
            st.success("Task added for this session.")
    st.markdown("---")
    st.markdown("### My task board")
    board=st.session_state.get("board",[])
    if board:
        board_df=pd.DataFrame(board)
        st.dataframe(board_df,use_container_width=True,hide_index=True)
        st.download_button("Download task board CSV",board_df.to_csv(index=False).encode(), "event_task_board.csv","text/csv")
        if st.button("Clear task board"): st.session_state["board"]=[]; st.rerun()
    else: st.caption("No tasks saved yet. Analyze a task and add it to the board.")

with report_tab:
    st.markdown('<div class="kicker">TEAM COMMUNICATION</div>',unsafe_allow_html=True)
    st.subheader("Daily operations report")
    st.write("Paste quick shift notes. The app sorts them into a simple report.")
    notes=st.text_area("Shift notes",placeholder="Catering delivery arrived.\nThe projector is not working in Room A.\nStaff finished setting up tables.",height=170)
    if st.button("Organize my report"):
        if not notes.strip(): st.warning("Add a few notes first.")
        else:
            groups=sort_notes(notes)
            text=f"EVENT CENTER DAILY REPORT — {date.today().isoformat()}\n\n"
            for title,items in groups.items():
                text+=title.upper()+"\n"+("".join(f"- {v}\n" for v in items) if items else "- None noted\n")+"\n"
            st.session_state["daily_report"]=text
    if st.session_state.get("daily_report"):
        st.code(st.session_state["daily_report"],language="text")
        st.download_button("Download daily report",st.session_state["daily_report"],"event_center_daily_report.txt","text/plain")
        st.caption("This feature sorts notes with keyword rules; it is not a separate generative AI model.")

with model_tab:
    st.markdown('<div class="kicker">HOW THE PREDICTION WORKS</div>',unsafe_allow_html=True)
    st.subheader("Model performance and transparency")
    p,q=st.columns(2)
    p.metric("Held-out test accuracy",f"{accuracy:.1%}")
    q.metric("Training / test examples",f"{train_n} / {test_n}")
    st.write("The data is split before text and category processing is fitted. The classifier is Logistic Regression.")
    rows=[]
    for label in LABELS:
        v=report.get(label,{})
        rows.append({"Priority":label,"Precision":f'{v.get("precision",0):.2f}',"Recall":f'{v.get("recall",0):.2f}',"F1 score":f'{v.get("f1-score",0):.2f}',"Test examples":int(v.get("support",0))})
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.caption("Confusion matrix: rows are actual priority; columns are predicted priority (High, Medium, Low).")
    st.dataframe(pd.DataFrame(matrix,index=LABELS,columns=LABELS),use_container_width=True)
    with st.expander("What data does it use?"):
        st.write("The CSV contains 60 fictional tasks across weddings, banquets, conferences, concerts, and festivals. Each row has a task description, event type, days until the event, and sample priority.")
    with st.expander("Important limitations"):
        st.write("- The dataset is small and fictional, so test results do not prove real-world accuracy.\n- The model learns patterns from sample labels and cannot understand every event's needs.\n- A manager should review every suggestion, especially safety, staffing, and client tasks.\n- Model scores are estimates, not certainty.\n- The daily report organizer uses keyword rules and does not create new facts.")
    st.caption("This is a school prototype, not a replacement for an event manager.")

st.markdown("---")
st.caption("EventManager AI · School prototype · Sample information is fictional")
