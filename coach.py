import json, os, re, sys, time, random, datetime, subprocess
from google import genai
from google.genai import types

# ---------- Settings ----------
MODEL = "gemini-3.5-flash-lite"   # change here if Google retires the model
FOLDER = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDER)                   # always work in the agent1 folder
FILE = "progress.json"
ANSWER_FILE = "answer.py"

client = genai.Client()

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

# ---------- Progress file ----------
def default_progress():
    return {"day": 0, "last_date": "", "streak": 0, "topic_index": 0,
            "tests": [], "mistakes": []}

def load():
    if os.path.exists(FILE):
        try:
            with open(FILE, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            print("progress.json looks damaged. Starting fresh (old file kept as progress_broken.json).")
            try:
                os.replace(FILE, "progress_broken.json")
            except OSError:
                pass
            data = default_progress()
    else:
        data = default_progress()
    for key, value in default_progress().items():
        data.setdefault(key, value)
    return data

def save(p):
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(p, f, indent=2)

# ---------- Safe call to Gemini ----------
def say(chat, message, retries=3):
    """Send a message to the coach. Never crashes the program."""
    for attempt in range(retries):
        try:
            return chat.send_message(message).text or "(empty reply, try again)"
        except Exception as e:
            err = str(e)
            if "404" in err or "NOT_FOUND" in err:
                return ("Model not found. Google may have retired it. "
                        "Open coach.py and change the MODEL line at the top "
                        "to a current model from https://ai.google.dev/gemini-api/docs/models")
            if "API key" in err or "API_KEY" in err or "401" in err or "403" in err:
                return "There is a problem with your API key. Check GEMINI_API_KEY and open a new window."
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                if attempt < retries - 1:
                    print("Free limit reached for a moment. Waiting 20 seconds...")
                    time.sleep(20)
                    continue
                return "Free daily limit reached. Try again later or tomorrow."
            if attempt < retries - 1:
                time.sleep(3)
                continue
            return f"Could not reach the coach right now: {err[:200]}"
    return "Could not reach the coach right now."

# ---------- Start of day ----------
p = load()
today = datetime.date.today()

if p["last_date"] != today.isoformat():
    yesterday = (today - datetime.timedelta(days=1)).isoformat()
    p["streak"] = p["streak"] + 1 if p["last_date"] == yesterday else 1
    if p["last_date"] != "":
        p["topic_index"] += 1          # new topic on every new day
    p["day"] += 1
    p["last_date"] = today.isoformat()
    save(p)

if p["topic_index"] >= len(CURRICULUM):
    print("You finished the whole curriculum! Great work.")
    input("Press Enter to close.")
    raise SystemExit

topic = CURRICULUM[p["topic_index"]]
recent = p["tests"][-5:]

scores = [t["score"] for t in p["tests"][-3:]]
if scores and sum(scores) / len(scores) >= 4:
    level = "hard: give a challenging exercise with a small twist"
elif scores and sum(scores) / len(scores) < 3:
    level = "easy: give a very simple exercise and explain slowly"
else:
    level = "medium"

system = f"""You are my patient coach for Python and beginner data science, AI and ML.
About me: B.Tech CSE (AI & ML) student. I know Java, SQL and DSA basics.
I am a COMPLETE BEGINNER in Python. Goal: MS in Data Science/AI/ML abroad or a job.
Today is Day {p['day']}. Streak: {p['streak']}.
Today's topic: {topic}
My recent test results: {recent}
My common mistakes so far: {p['mistakes'][-8:]}
Exercise difficulty today: {level}

Rules:
- Teach only today's topic. Use very simple words, short explanations,
  and compare with Java where helpful.
- Give 2 or 3 small code examples, then one practice exercise.
- When I send code, review it kindly and let me retry.
- Bring up my common mistakes naturally and give me small practice on them.
- Every second day, add a short DSA problem in Python.
- Every fifth day, suggest a mini project idea for my GitHub portfolio.
- Never write code that deletes files or uses the network.
- Keep replies short."""

chat = client.chats.create(
    model=MODEL,
    config=types.GenerateContentConfig(system_instruction=system),
)

# ---------- Running code ----------
def run_file(path, timeout=10):
    try:
        r = subprocess.run([sys.executable, path], capture_output=True,
                           text=True, timeout=timeout, input="", cwd=FOLDER)
        return (r.stdout + r.stderr).strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return f"Stopped: ran longer than {timeout} seconds. Maybe an endless loop?"

def read_answer():
    if not os.path.exists(ANSWER_FILE):
        print("answer.py not found. Create it in the agent1 folder, write your code, and try again.")
        return None
    with open(ANSWER_FILE, encoding="utf-8") as f:
        return f.read()

def send_code():
    code = read_answer()
    if code is None:
        return
    output = run_file(ANSWER_FILE)
    print("\n--- Output ---")
    print(output)
    print("--------------")
    msg = ("Here is my code from answer.py:\n\n" + code +
           "\n\nIt produced this real output:\n" + output +
           "\n\nReview it kindly. Use the real output. If there is an error, "
           "explain it simply and do not give the full fix at once.")
    print("Coach:", say(chat, msg))

def check_with_tests():
    code = read_answer()
    if code is None:
        return
        ask = ("For the current exercise, write 3 small test cases for my code. "
           "Reply with ONLY Python code using assert statements, no explanation, "
           "no markdown fences. Do not use files or the network. My code is:\n\n" + code)
    tests = say(chat, ask)
    tests = tests.replace("```python", "").replace("```", "").strip()
    with open("test_answer.py", "w", encoding="utf-8") as f:
        f.write(code + "\n\n# ---- tests ----\n" + tests + "\nprint('ALL TESTS PASSED')\n")
    result = run_file("test_answer.py")
    print("\n--- Test result ---")
    print(result)
    print("-------------------")
    print("Coach:", say(chat, "The tests gave this result:\n" + result +
                    "\nExplain simply what passed or failed. Do not give the full fix."))

# ---------- Test mode ----------
def run_test():
    msg = f"Start a test on '{topic}'. Ask question 1 of 5 only. Do not give the answer."
    for i in range(5):
        q = say(chat, msg)
        print(f"\nCoach: {q}")
        a = input("Your answer: ")
        if i < 4:
            msg = f"My answer: {a}. Do not say if it is correct. Ask question {i+2} of 5 only."
        else:
            msg = (f"My answer: {a}. That was the last question. Grade all 5 answers, "
                   "explain my mistakes briefly, and end with a final line exactly like: SCORE: X/5")
    result = say(chat, msg)
    print("\nCoach:", result)
    m = re.search(r"SCORE:\s*(\d)\s*/\s*5", result)
    if not m:
        print("Could not read the score, test not saved.")
        return
    score = int(m.group(1))
    p["tests"].append({"date": today.isoformat(), "topic": topic, "score": score})
    extra = say(chat, "In one short line, name the main concept I got wrong in this test. "
                      "If I got everything right, reply exactly: NONE").strip()
    if extra.upper() != "NONE" and len(extra) < 200:
        p["mistakes"].append(f"{topic}: {extra}")
    if score >= 4:
        print("PASSED! Great work. A new topic comes tomorrow.")
    else:
        print("Not yet. Review this topic, and try the test again. A new topic still comes tomorrow.")
    save(p)

def history():
    if not p["tests"]:
        print("No tests yet.")
    for t in p["tests"]:
        print(f"{t['date']} | {t['topic']} | {t['score']}/5")

# ---------- Main loop ----------
hint_level = 0
print(f"Day {p['day']} | Streak {p['streak']} | Topic {p['topic_index']+1}/{len(CURRICULUM)}")
print("Commands: send, hint, solution, check, note <text>, test, history, quit")
print("Coach:", say(chat, "Start today's lesson."))

while True:
    try:
        user = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not user:
        continue
    cmd = user.lower()
    if cmd == "quit":
        break
    elif cmd == "test":
        run_test()
    elif cmd == "history":
        history()
    elif cmd == "send":
        send_code()
    elif cmd == "check":
        check_with_tests()
    elif cmd == "hint":
        hint_level += 1
        if hint_level == 1:
            ask = "Give me a very small hint for the current exercise. Do not show code."
        elif hint_level == 2:
            ask = "Give me a bigger hint, and show only the first line or the idea of the code."
        else:
            ask = "Give me a detailed hint with a partial code outline, but not the full answer."
        print("Coach:", say(chat, ask))
    elif cmd == "solution":
        print("Coach:", say(chat, "Show the full solution for the current exercise "
                                  "and explain each line simply."))
        hint_level = 0
    elif cmd.startswith("note "):
        p["mistakes"].append(user[5:].strip())
        save(p)
        print("Saved to your mistakes notebook.")
    else:
        print("Coach:", say(chat, user))

save(p)
print("Progress saved. See you tomorrow!")
input("Press Enter to close.")