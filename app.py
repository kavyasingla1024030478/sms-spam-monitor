import re, time, pandas as pd, streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

URL = 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv'

def clean(t):
    t = re.sub(r'\d+', ' num ', t.lower())
    return re.sub(r'[^a-z ]', ' ', t)

@st.cache_resource
def load():
    df = pd.read_csv(URL, sep='\t', names=['label', 'text']).dropna().drop_duplicates()
    m = make_pipeline(TfidfVectorizer(preprocessor=clean, stop_words='english'),
                      LogisticRegression(class_weight='balanced', max_iter=1000))
    m.fit(df.text, df.label == 'spam')
    return m

model = load()
log = st.session_state.setdefault('log', [])
st.title('Real-Time SMS Spam Monitor')
msg = st.chat_input('Type or paste an incoming message')
if msg:
    s = time.perf_counter()
    p = model.predict_proba([msg])[0, 1]
    log.append({'message': msg, 'spam probability': round(p, 2),
                'verdict': 'SPAM' if p >= .5 else 'ham',
                'latency ms': round((time.perf_counter() - s) * 1000, 2)})
if log:
    d = pd.DataFrame(log)
    if d.verdict.iloc[-1] == 'SPAM':
        st.error('Alert: the latest message looks like spam')
    a, b, c = st.columns(3)
    a.metric('Messages', len(d))
    b.metric('Spam', int((d.verdict == 'SPAM').sum()))
    c.metric('Avg latency (ms)', round(d['latency ms'].mean(), 2))
    st.line_chart(d['spam probability'])
    st.dataframe(d.iloc[::-1], hide_index=True)
