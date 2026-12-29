import re, time, pandas as pd, streamlit as st
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

URL = 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv'
st.set_page_config(page_title='SMS Spam Monitor', page_icon='📩', layout='wide')

def clean(t):
    t = re.sub(r'\d+', ' num ', t.lower())
    return re.sub(r'[^a-z ]', ' ', t)

@st.cache_resource(show_spinner='Training the model...')
def load():
    df = pd.read_csv(URL, sep='\t', names=['label', 'text']).dropna().drop_duplicates()
    X_train, X_test, y_train, _ = train_test_split(
        df.text, df.label == 'spam', test_size=0.2, stratify=df.label == 'spam', random_state=42)
    m = make_pipeline(TfidfVectorizer(preprocessor=clean, stop_words='english'),
                      LogisticRegression(class_weight='balanced', max_iter=1000))
    return m.fit(X_train, y_train), list(X_test)   # stream only unseen messages

model, unseen = load()
log = st.session_state.setdefault('log', [])

def process(msg, source):
    if not clean(msg).strip():            # noise filter
        st.toast('Skipped: no readable text')
        return
    start = time.perf_counter()
    p = model.predict_proba([msg])[0, 1]
    ms = (time.perf_counter() - start) * 1000
    log.append({'time': datetime.now().strftime('%H:%M:%S'), 'source': source, 'message': msg,
                'spam probability': round(float(p), 2),
                'verdict': 'SPAM' if p >= threshold else 'ham', 'latency ms': round(ms, 2)})

def reasons(msg):
    vec, clf = model[0], model[1]
    row = vec.transform([msg]).tocoo()
    names = vec.get_feature_names_out()
    scores = {names[j]: v * clf.coef_[0][j] for j, v in zip(row.col, row.data)}
    top = sorted((w for w in scores if scores[w] > 0), key=scores.get, reverse=True)[:5]
    return ', '.join('numbers' if w == 'num' else w for w in top)

with st.sidebar:
    st.header('Controls')
    threshold = st.slider('Spam threshold', 0.1, 0.9, 0.5, 0.05)
    window = st.slider('Window size (messages)', 5, 30, 10)
    run = st.button('▶ Start live stream', type='primary', width='stretch')
    if st.button('Clear', width='stretch'):
        log.clear()
    st.caption('The live stream replays 25 messages the model has not seen.')

st.title('📩 Real-Time SMS Spam Monitor')
msg = st.chat_input('Type or paste an incoming message')
if msg:
    process(msg, 'typed')

board = st.empty()

def draw():
    with board.container():
        if not log:
            st.info('Type a message below or start the live stream.')
            return
        d = pd.DataFrame(log)
        last = d.iloc[-1]
        rate = (d.verdict.tail(window) == 'SPAM').mean()
        if last.verdict == 'SPAM':
            st.error(f"Spam detected. Words that raised the score: {reasons(last.message) or 'none'}")
        else:
            st.success('Latest message looks safe.')
        if len(d) >= window and rate > 0.2:
            st.warning(f'Spam burst: {rate:.0%} of the last {window} messages are spam.')
        a, b, c, e = st.columns(4)
        a.metric('Messages', len(d))
        b.metric('Spam', int((d.verdict == 'SPAM').sum()))
        c.metric('Avg latency (ms)', round(d['latency ms'].mean(), 2))
        e.metric('Messages per second', int(1000 / max(d['latency ms'].mean(), 0.01)))
        st.line_chart(d['spam probability'])
        st.dataframe(d[['verdict', 'spam probability', 'message', 'time', 'source', 'latency ms']].iloc[::-1], hide_index=True, width='stretch')
        st.download_button('Download log (CSV)', d.to_csv(index=False), 'spam_log.csv',
                           key=f'dl{len(d)}')

if run:
    for text in pd.Series(unseen).sample(25):
        process(text, 'stream')
        draw()
        time.sleep(0.6)
else:
    draw()
