import json, os, re, sys, time, datetime, subprocess
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# ---------- Settings ----------
MODEL = "gemini-3.5-flash-lite"   # change here if Google retires the model
FOLDER = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDER)
PROGRESS_FILE = "progress.json"
CHAT_FILE = "chat_today.json"
ANSWER_FILE = "answer.py"
TEST_FILE = "test_answer.py"

st.set_page_config(page_title="Python Coach", page_icon="🐍", layout="wide")

st.markdown("""
<style>
.hero {padding: 1.1rem 1.4rem; border-radius: 16px; margin-bottom: 1rem;
       background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);}
.hero h1 {margin: 0; font-size: 1.8rem; color: white;}
.hero p {margin: .35rem 0 0 0; color: white; font-size: 1.02rem;}
.pill {display: inline-block; padding: .15rem .7rem; margin-right: .4rem; border-radius: 999px;
       background: rgba(255,255,255,.22); color: white; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

CURRICULUM = [
    "Python basics: setup, print, variables, data types (compare with Java)",
    "Strings and input/output",
    "Operators and if/else",
    "Loops: for and while",
    "Lists and tuples",
    "Dictionaries and sets",
    "Functions",
    "Files and error handling",
    "OOP in Python (classes)",
    "Modules, pip, virtual environments",
    "NumPy basics",
    "Pandas: loading and exploring data",
    "Pandas: cleaning and grouping data",
    "Matplotlib and Seaborn charts",
    "Statistics basics: mean, median, std, distributions",
    "Probability basics",
    "Linear algebra basics for ML",
    "What is machine learning, train/test split",
    "Linear regression with scikit-learn",
    "Classification: logistic regression, decision trees",
    "Model evaluation: accuracy, precision, recall, overfitting",
    "Mini project: predict something from a real dataset",
    "Intro to neural networks and deep learning",
    "Portfolio: GitHub and README",
]

STARTER_CODE = '# Write your solution here, then press Run\nprint("Hello, coach!")\n'

HINTS = [
    "Give me a very small hint for the current exercise. Do not show code.",
    "Give me a bigger hint, and show only the first line or the idea of the code.",
    "Give me a detailed hint with a partial code outline, but not the full answer.",
]

# ---------- Progress file ----------
def default_progress():
    return {"day": 0, "last_date": "", "streak": 0, "topic_index": 0,
            "tests": [], "mistakes": [], "activity": {}}

def load():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            try:
                os.replace(PROGRESS_FILE, "progress_broken.json")
            except OSError:
                pass
            data = default_progress()
    else:
        data = default_progress()
    for key, value in default_progress().items():
        data.setdefault(key, value)
    return data

def save(data):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def write_file(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def read_answer_file():
    if os.path.exists(ANSWER_FILE):
        try:
            with open(ANSWER_FILE, encoding="utf-8") as f:
                return f.read()
        except OSError:
            pass
    return STARTER_CODE

# ---------- Start of day: a new topic every new day ----------
p = load()
today = datetime.date.today()
today_s = today.isoformat()

if p["last_date"] != today_s:
    yesterday = (today - datetime.timedelta(days=1)).isoformat()
    p["streak"] = p["streak"] + 1 if p["last_date"] == yesterday else 1
    if p["last_date"] != "":
        p["topic_index"] += 1
    p["day"] += 1
    p["last_date"] = today_s
    save(p)

if p["topic_index"] >= len(CURRICULUM):
    st.balloons()
    st.title("🎓 You finished the whole curriculum!")
    st.write("Great work. Now build projects and put them on GitHub.")
    st.stop()

topic = CURRICULUM[p["topic_index"]]

def mark(key):
    act = p["activity"].setdefault(today_s, {})
    if not act.get(key):
        act[key] = True
        save(p)

# ---------- Gemini ----------
@st.cache_resource
def get_client():
    return genai.Client()

try:
    client = get_client()
except Exception:
    st.error("No API key found. Save GEMINI_API_KEY, open a NEW terminal, and start the coach again.")
    st.stop()

def friendly_error(e):
    err = str(e)
    if "404" in err or "NOT_FOUND" in err:
        return ("Model not found. Google may have retired it. Open app.py and change the MODEL line "
                "at the top to a current model from https://ai.google.dev/gemini-api/docs/models"), False
    if "API key" in err or "API_KEY" in err or "401" in err or "403" in err:
        return "There is a problem with your API key. Check GEMINI_API_KEY and open a new terminal.", False
    if "429" in err or "RESOURCE_EXHAUSTED" in err:
        return "Free limit reached for now. Wait a minute and try again, or come back tomorrow.", True
    return "Could not reach the coach: " + err[:200], True

def safe_call(fn, retries=3):
    last = "Could not reach the coach right now."
    for attempt in range(retries):
        try:
            text = fn()
            if text:
                return True, text
            last = "The coach sent an empty reply. Please try again."
        except Exception as e:
            last, retry = friendly_error(e)
            if not retry:
                return False, last
        if attempt < retries - 1:
            time.sleep(6)
    return False, last

def difficulty():
    scores = [t["score"] for t in p["tests"][-3:]]
    if scores and sum(scores) / len(scores) >= 4:
        return "hard: give a challenging exercise with a small twist"
    if scores and sum(scores) / len(scores) < 3:
        return "easy: give a very simple exercise and explain slowly"
    return "medium"

def build_system():
    return f"""You are my patient coach for Python and beginner data science, AI and ML.
About me: B.Tech CSE (AI & ML) student. I know Java, SQL and DSA basics.
I am a COMPLETE BEGINNER in Python. Goal: MS in Data Science/AI/ML abroad or a job.
Today is Day {p['day']}. Streak: {p['streak']}.
Today's topic: {topic}
My recent test results: {p['tests'][-5:]}
My common mistakes so far: {p['mistakes'][-8:]}
Exercise difficulty today: {difficulty()}

Rules:
- Teach only today's topic. Use very simple words, short explanations,
  and compare with Java where helpful.
- Give 2 or 3 small code examples, then ONE practice exercise. Remember that exercise.
- When I send code, review it ONLY against the exercise you gave me. Never invent new requirements.
- Bring up my common mistakes naturally and give me small practice on them.
- Every second day, add a short DSA problem in Python.
- Every fifth day, suggest a mini project idea for my GitHub portfolio.
- Never write code that deletes files or uses the network.
- Use markdown with code blocks. Keep replies short and friendly."""

def build_chat(history_msgs):
    hist = []
    for m in history_msgs:
        role = "user" if m["role"] == "user" else "model"
        hist.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
    config = types.GenerateContentConfig(system_instruction=build_system())
    try:
        return client.chats.create(model=MODEL, config=config, history=hist)
    except Exception:
        return client.chats.create(model=MODEL, config=config)

# ---------- Today's chat is saved, so a refresh does not lose the lesson ----------
def save_chat():
    write_file(CHAT_FILE, json.dumps(
        {"date": today_s, "topic": topic, "messages": st.session_state.msgs}, indent=2))

def load_chat():
    if os.path.exists(CHAT_FILE):
        try:
            with open(CHAT_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("date") == today_s and data.get("topic") == topic:
                msgs = data.get("messages", [])
                while msgs and msgs[-1]["role"] != "assistant":
                    msgs.pop()
                if msgs and msgs[0]["role"] == "user":
                    return msgs
        except (json.JSONDecodeError, OSError, KeyError, TypeError):
            pass
    return []

if st.session_state.get("session_date") != today_s:
    st.session_state.session_date = today_s
    st.session_state.msgs = load_chat()
    st.session_state.chat = build_chat(st.session_state.msgs)
    st.session_state.hint_level = 0
    st.session_state.quiz = None
    st.session_state.quiz_result = None
    st.session_state.run_output = ""
    st.session_state.feedback = ""
    st.session_state.lesson_tried = False
    if "code" not in st.session_state:
        st.session_state.code = read_answer_file()
    if "stdin" not in st.session_state:
        st.session_state.stdin = ""

def ask(prompt, show=None, hide_reply=False):
    """Send a message to the coach. Returns the reply text, or None if it failed."""
    msgs = st.session_state.msgs
    msgs.append({"role": "user", "content": prompt,
                 "show": prompt if show is None else show})
    ok, text = safe_call(lambda: st.session_state.chat.send_message(prompt).text)
    if ok:
        msgs.append({"role": "assistant", "content": text,
                     "show": "" if hide_reply else text})
        save_chat()
        return text
    msgs.pop()
    st.error(text)
    return None

# ---------- Running code safely (10 second limit) ----------
def run_file(path, stdin_text="", timeout=10):
    try:
        r = subprocess.run(
            [sys.executable, path], capture_output=True, encoding="utf-8", errors="replace",
            timeout=timeout, input=stdin_text, cwd=FOLDER,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        out = (r.stdout + r.stderr).strip() or "(no output)"
        if "EOFError" in out:
            out += "\n\nYour program asked for input(). Type the values in the 'Program input' box, one per line."
        return out
    except subprocess.TimeoutExpired:
        return f"Stopped: the program ran longer than {timeout} seconds. Maybe an endless loop?"

# ---------- Quiz helpers ----------
def parse_quiz(text):
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    quiz = []
    for item in data:
        try:
            opts = [str(o) for o in item["options"]]
            ans = int(item["answer"])
            if len(opts) >= 2 and 0 <= ans < len(opts):
                quiz.append({"q": str(item["q"]), "options": opts,
                             "answer": ans, "why": str(item.get("why", ""))})
        except (KeyError, TypeError, ValueError):
            continue
    return quiz[:5] if len(quiz) >= 3 else None

def make_quiz():
    prompt = (
        "Create a 5-question multiple choice quiz for a beginner on this topic: " + topic + ". "
        "Reply with ONLY a JSON list, no markdown fences and no extra text. "
        'Each item looks like: {"q": "question text", "options": ["A", "B", "C", "D"], '
        '"answer": 0, "why": "one short sentence"}. '
        '"answer" is the index (0 to 3) of the correct option. '
        "Keep any code short and put it inside the question text on one line."
    )
    for _ in range(2):
        ok, text = safe_call(lambda: client.models.generate_content(model=MODEL, contents=prompt).text)
        if not ok:
            st.error(text)
            return None
        quiz = parse_quiz(text)
        if quiz:
            return quiz
    return None

def cheer(streak):
    if streak >= 30:
        return "🏆 30 days in a row! You are unstoppable."
    if streak >= 14:
        return "🥇 Two weeks strong! Your future self says thank you."
    if streak >= 7:
        return "🥈 A full week! This is becoming a real habit."
    if streak >= 3:
        return "🔥 Three days in a row. Keep the fire going!"
    return "🌱 Every day counts. Let's learn something new today."

# ---------- Header ----------
st.markdown(f"""
<div class="hero">
<h1>🐍 Python Coach</h1>
<p>{cheer(p['streak'])}</p>
<p><span class="pill">📘 {topic}</span><span class="pill">🔥 {p['streak']}-day streak</span><span class="pill">📅 Day {p['day']}</span></p>
</div>
""", unsafe_allow_html=True)

# ---------- Start today's lesson ----------
if not st.session_state.msgs and not st.session_state.lesson_tried:
    st.session_state.lesson_tried = True
    with st.spinner("Your coach is preparing today's lesson..."):
        ask("Start today's lesson.", show="")

# ---------- Chat box at the bottom of the page ----------
user_text = st.chat_input("Ask your coach anything about today's topic...")
if user_text:
    with st.spinner("Coach is thinking..."):
        if ask(user_text):
            mark("asked")
            st.toast("Coach replied. See the Lesson tab.", icon="💬")

tab_lesson, tab_practice, tab_quiz, tab_progress = st.tabs(
    ["💬 Lesson", "💻 Practice", "📝 Quiz", "📈 Progress"])

# ---------- Lesson tab ----------
with tab_lesson:
    c1, c2, c3 = st.columns(3)
    quick = None
    if c1.button("🧸 Explain simpler"):
        quick = "Explain today's topic again in simpler words with a new example."
    if c2.button("🔁 Another example"):
        quick = "Give me one more small code example for today's topic, then explain it line by line."
    if c3.button("🎯 New exercise"):
        quick = "Give me a new practice exercise for today's topic. Do not show the solution."
    if quick:
        with st.spinner("Coach is thinking..."):
            if ask(quick):
                mark("asked")

    if not st.session_state.msgs:
        st.info("The lesson did not load. Check the message above, then try again.")
        if st.button("🔄 Try again"):
            st.session_state.lesson_tried = False
            st.rerun()

    for m in st.session_state.msgs:
        if m.get("show"):
            who = "user" if m["role"] == "user" else "assistant"
            with st.chat_message(who, avatar="🧑‍🎓" if who == "user" else "🐍"):
                st.markdown(m["show"])

# ---------- Practice tab ----------
with tab_practice:
    st.markdown("Write your solution, press **Run**, and ask the coach to review it. Try hints before the solution!")
    left, right = st.columns([3, 2])
    out_box = right.container()
    with left:
        st.text_area("Your code (saved to answer.py)", key="code", height=320)
        st.text_area("Program input (only if your code uses input(), one value per line)",
                     key="stdin", height=70)
        b1, b2, b3, b4, b5 = st.columns(5)
        run_clicked = b1.button("▶ Run", type="primary")
        review_clicked = b2.button("🧠 Review")
        hint_clicked = b3.button("💡 Hint")
        tests_clicked = b4.button("✅ Tests")
        solution_clicked = b5.button("🔓 Solution")
    feedback_box = st.container()

    code = st.session_state.code
    stdin_text = st.session_state.stdin
    if stdin_text and not stdin_text.endswith("\n"):
        stdin_text += "\n"

    if run_clicked or review_clicked or tests_clicked:
        write_file(ANSWER_FILE, code)

    if run_clicked:
        st.session_state.run_output = run_file(ANSWER_FILE, stdin_text)
        mark("ran")

    if review_clicked:
        st.session_state.run_output = run_file(ANSWER_FILE, stdin_text)
        mark("ran")
        prompt = ("Here is my code:\n\n" + code +
                  "\n\nIt produced this real output:\n" + st.session_state.run_output +
                  "\n\nReview it ONLY against the exercise you gave me in today's lesson. "
                  "Do not invent new requirements. Use the real output. "
                  "If there is an error, explain it simply and do not give the full fix at once.")
        with st.spinner("Coach is reviewing your code..."):
            reply = ask(prompt, show="📤 Sent my code for review")
        if reply:
            st.session_state.feedback = reply

    if hint_clicked:
        st.session_state.hint_level += 1
        level = min(st.session_state.hint_level, len(HINTS))
        with st.spinner("Thinking of a hint..."):
            reply = ask(HINTS[level - 1], show=f"💡 Hint number {level}")
        if reply:
            st.session_state.feedback = reply

    if solution_clicked:
        with st.spinner("Writing the solution..."):
            reply = ask("Show the full solution for the current exercise and explain each line simply.",
                        show="🔓 Show me the solution")
        st.session_state.hint_level = 0
        if reply:
            st.session_state.feedback = reply

    if tests_clicked:
        test_prompt = ("For the current exercise, write 3 small test cases for my code. "
                       "Reply with ONLY Python code using assert statements, no explanation, "
                       "no markdown fences. Do not use files or the network. My code is:\n\n" + code)
        with st.spinner("Writing and running tests..."):
            tests = ask(test_prompt, show="", hide_reply=True)
            if tests:
                tests = re.sub(r"```(python)?", "", tests).strip()
                write_file(TEST_FILE, code + "\n\n# ---- tests ----\n" + tests +
                           "\nprint('ALL TESTS PASSED')\n")
                result = run_file(TEST_FILE, stdin_text)
                st.session_state.run_output = "TEST RESULT:\n" + result
                mark("ran")
                reply = ask("The tests gave this result:\n" + result +
                            "\nExplain simply what passed or failed. Do not give the full fix.",
                            show="✅ Ran automatic tests on my code")
                if reply:
                    st.session_state.feedback = reply

    with out_box:
        st.markdown("**Output**")
        st.code(st.session_state.run_output or "(press Run to see the output)", language="text")

    with feedback_box:
        if st.session_state.feedback:
            st.markdown("#### 🧑‍🏫 Coach says")
            st.markdown(st.session_state.feedback)

# ---------- Quiz tab ----------
with tab_quiz:
    st.markdown("### 📝 Quick quiz")
    quiz = st.session_state.quiz
    result = st.session_state.quiz_result

    if quiz is None:
        st.write("5 multiple choice questions on today's topic. Score 4 or more to pass.")
        if st.button("🚀 Start quiz", type="primary"):
            for i in range(10):
                st.session_state.pop(f"q{i}", None)
            with st.spinner("Writing your quiz..."):
                new_quiz = make_quiz()
            if new_quiz:
                st.session_state.quiz = new_quiz
                st.session_state.quiz_result = None
                st.rerun()
            else:
                st.error("Could not make the quiz this time. Please press Start quiz again.")

    elif result is None:
        with st.form("quiz_form"):
            answers = []
            for i, q in enumerate(quiz):
                st.markdown(f"**Q{i + 1}. {q['q']}**")
                answers.append(st.radio("Choose one", q["options"], index=None,
                                        key=f"q{i}", label_visibility="collapsed"))
            submitted = st.form_submit_button("Submit answers")
        if submitted:
            if any(a is None for a in answers):
                st.warning("Please answer every question first.")
            else:
                picks = [q["options"].index(a) for q, a in zip(quiz, answers)]
                score = sum(1 for q, pick in zip(quiz, picks) if pick == q["answer"])
                p["tests"].append({"date": today_s, "topic": topic, "score": score})
                for q, pick in zip(quiz, picks):
                    if pick != q["answer"]:
                        p["mistakes"].append(f"{topic}: {q['q'][:80]}")
                p["mistakes"] = p["mistakes"][-50:]
                save(p)
                mark("quiz")
                st.session_state.quiz_result = {"score": score, "picks": picks, "celebrated": False}
                st.rerun()

    else:
        score = result["score"]
        if score >= 4:
            st.success(f"🎉 You scored {score}/5. Passed! A new topic comes tomorrow.")
            if not result["celebrated"]:
                st.balloons()
                result["celebrated"] = True
        else:
            st.warning(f"You scored {score}/5. Review the lesson and try again. You can do it!")
        for i, (q, pick) in enumerate(zip(quiz, result["picks"])):
            good = pick == q["answer"]
            st.markdown(f"{'✅' if good else '❌'} **Q{i + 1}. {q['q']}**")
            st.markdown(f"Your answer: {q['options'][pick]}")
            if not good:
                st.markdown(f"Correct answer: **{q['options'][q['answer']]}**")
            if q["why"]:
                st.caption(q["why"])
        if st.button("🔁 New quiz"):
            for i in range(10):
                st.session_state.pop(f"q{i}", None)
            st.session_state.quiz = None
            st.session_state.quiz_result = None
            st.rerun()

# ---------- Progress tab ----------
with tab_progress:
    st.markdown("### 📈 Your progress")
    tests = p["tests"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Tests taken", len(tests))
    k2.metric("Average score", f"{sum(t['score'] for t in tests) / len(tests):.1f} / 5" if tests else "-")
    k3.metric("Topics unlocked", p["topic_index"] + 1)
    if tests:
        chart = pd.DataFrame(
            {"Score out of 5": [t["score"] for t in tests]},
            index=[f"{i + 1:02d} {t['topic'][:14]}" for i, t in enumerate(tests)])
        st.bar_chart(chart)
    else:
        st.info("Take your first quiz to see your score chart here.")

    with st.expander("🗺️ Your roadmap", expanded=True):
        for i, t in enumerate(CURRICULUM):
            icon = "✅" if i < p["topic_index"] else ("👉" if i == p["topic_index"] else "⬜")
            st.markdown(f"{icon} {i + 1}. {t}")

    with st.expander("📒 Mistakes notebook"):
        if p["mistakes"]:
            for item in p["mistakes"][-10:]:
                st.markdown(f"- {item}")
        else:
            st.write("No mistakes saved yet. That is fine. Mistakes are how we learn!")

# ---------- Sidebar (written last, so it always shows the latest numbers) ----------
def save_note_cb():
    note = st.session_state.get("note_in", "").strip()
    if note:
        q = load()
        q["mistakes"].append(note)
        save(q)
        st.session_state.note_in = ""
        st.toast("Saved to your mistakes notebook", icon="📒")

def restart_lesson_cb():
    try:
        os.remove(CHAT_FILE)
    except OSError:
        pass
    st.session_state.session_date = None

with st.sidebar:
    st.markdown("## 🐍 Python Coach")
    m1, m2 = st.columns(2)
    m1.metric("🔥 Streak", p["streak"])
    m2.metric("📅 Day", p["day"])
    st.progress((p["topic_index"] + 1) / len(CURRICULUM),
                text=f"Topic {p['topic_index'] + 1} of {len(CURRICULUM)}")

    st.markdown("### 🎯 Today's goals")
    act = p["activity"].get(today_s, {})
    goals = [("asked", "Ask the coach a question"),
             ("ran", "Run your code"),
             ("quiz", "Finish today's quiz")]
    done = sum(1 for key, _ in goals if act.get(key))
    st.progress(done / len(goals))
    for key, label in goals:
        st.markdown(("✅ " if act.get(key) else "⬜ ") + label)
    if done == len(goals):
        st.success("All goals done! See you tomorrow 🎉")

    st.divider()
    st.text_input("📒 Save a mistake", key="note_in", placeholder="e.g. forgot the colon after if")
    st.button("Save note", on_click=save_note_cb)
    st.button("🔄 Restart today's lesson", on_click=restart_lesson_cb)