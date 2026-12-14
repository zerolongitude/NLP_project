"""Equational reasoning pilot • Python 3.10+ • standard library only."""
from pathlib import Path
from itertools import product
from datetime import datetime, timezone
import json
import random
import sys

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "attempts.jsonl"
RULES = {
    "C": "(a*b) = (b*a)",
    "A": "((a*b)*c) = (a*(b*c))",
    "I": "(a*a) = a",
}

# Each row contains the rules, a checked path and an alternative target.
# Only the question and requested action are sent to the clipboard.
PAIRS = [
    ("C", "((x*y)*z) (z*(x*y)) (z*(y*x))", "(x*(y*z))"),
    ("C", "(x*(y*z)) ((y*z)*x) ((z*y)*x)", "((x*z)*y)"),
    ("C", "((x*y)*(z*w)) ((y*x)*(z*w)) ((y*x)*(w*z))", "((x*z)*(y*w))"),
    ("C", "(((x*y)*z)*w) (w*((x*y)*z)) (w*(z*(x*y)))", "(w*(y*(x*z)))"),
    ("A", "((x*y)*z) (x*(y*z))", "(y*(x*z))"),
    ("A", "(((x*y)*z)*w) ((x*y)*(z*w)) (x*(y*(z*w)))", "(x*(y*(w*z)))"),
    ("A", "((x*(y*z))*w) (x*((y*z)*w)) (x*(y*(z*w)))", "(z*(y*(x*w)))"),
    ("A", "(x*(y*(z*x))) ((x*y)*(z*x)) (((x*y)*z)*x)", "(((z*y)*x)*x)"),
    ("I", "((x*x)*(y*y)) (x*(y*y)) (x*y)", "(y*x)"),
    ("I", "((x*y)*(x*y)) (x*y) ((x*x)*y)", "((y*y)*x)"),
    ("AI", "(((x*x)*y)*z) ((x*y)*z) (x*(y*z))", "(y*(x*z))"),
    ("AI", "(x*((y*z)*z)) (x*(y*(z*z))) (x*(y*z)) ((x*y)*z)", "((x*z)*y)"),
]

def make_items():
    items = []
    for i, (rules, chain, wrong) in enumerate(PAIRS):
        steps = chain.split()
        items.extend([(rules, steps[0], steps[-1], steps, i),
                      (rules, steps[0], wrong, None, i)])
    rng = random.Random(1847)
    tail = items[2:]
    rng.shuffle(tail)
    return items[:2] + tail

ITEMS = make_items()

def parse(s):
    if not isinstance(s, str) or len(s) > 400:
        raise ValueError("表达式应为不超过 400 字符的字符串")
    chars = iter("".join(s.split()))
    def read():
        ch = next(chars, "")
        if ch in set("xyzw"):
            return ch
        if ch == "(":
            a = read()
            if next(chars, "") == "*":
                b = read()
                if next(chars, "") == ")":
                    return (a, b)
        raise ValueError("请用 x、y、z、w 和带完整括号的二元运算，例如 (x*y)")
    term = read()
    if next(chars, None) is not None:
        raise ValueError("表达式末尾有多余内容")
    return term

def rewrites(t, rules):
    if "I" in rules:
        yield (t, t)
    if isinstance(t, str):
        return
    a, b = t
    if "C" in rules:
        yield (b, a)
    if "I" in rules and a == b:
        yield a
    if "A" in rules:
        if isinstance(a, tuple):
            yield (a[0], (a[1], b))
        if isinstance(b, tuple):
            yield ((a, b[0]), b[1])
    for new in rewrites(a, rules):
        yield (new, b)
    for new in rewrites(b, rules):
        yield (a, new)

def evaluate(term, env, table):
    if isinstance(term, str):
        return env[term]
    return table[evaluate(term[0], env, table)][evaluate(term[1], env, table)]

def check(item, action, obj):
    rules, left, right = item[:3]
    if not isinstance(obj, dict):
        return False, "format", "应提交一个 JSON 对象。"
    if action == "P":
        steps = obj.get("steps")
        if not isinstance(steps, list) or not 2 <= len(steps) <= 32:
            return False, "format", "steps 必须是含 2–32 个表达式的列表。"
        try:
            path = [parse(s) for s in steps]
        except ValueError as e:
            return False, "format", str(e)
        if path[0] != parse(left) or path[-1] != parse(right):
            return False, "endpoints", "证明的起点或终点与题目不符。"
        for i, (a, b) in enumerate(zip(path, path[1:])):
            if b not in rewrites(a, rules):
                return False, "rewrite", f"第 {i+1} 步不能用一条已知等式完成。"
        return True, "valid", f"证明通过，共 {len(path)-1} 步。"
    if action != "D":
        raise ValueError("未知方向")
    m = obj.get("table")
    if not (isinstance(m, list) and len(m) == 2 and
            all(isinstance(row, list) and len(row) == 2 and
                all(type(v) is int and v in (0, 1) for v in row) for row in m)):
        return False, "format", "table 应为 2×2 数组，每个元素为整数 0 或 1。"
    for a, b, c in product(range(2), repeat=3):
        if "C" in rules and m[a][b] != m[b][a]:
            return False, "premise", f"交换律在 a={a}, b={b} 时失败。"
        if "A" in rules and m[m[a][b]][c] != m[a][m[b][c]]:
            return False, "premise", f"结合律在 a={a}, b={b}, c={c} 时失败。"
        if "I" in rules and m[a][a] != a:
            return False, "premise", f"幂等律在 a={a} 时失败。"
    l, r = parse(left), parse(right)
    names = sorted(set(left+right) & set("xyzw"))
    for values in product(range(2), repeat=len(names)):
        env = dict(zip(names, values))
        if evaluate(l, env, m) != evaluate(r, env, m):
            return True, "valid", f"反例通过。使左右不等的赋值为 {env}。"
    return False, "target", "此表满足前提，但所有赋值下目标都成立。"

def prompt(item, action):
    rules, left, right = item[:3]
    laws = " and ".join(RULES[k] for k in rules)
    intro = (f"Let * be a binary operation. The only given laws, for all inputs, are {laws}.\n"
             f"Target identity: {left} = {right}.\n")
    if action == "ROUTE":
        return intro + ('You have one attempt to obtain a verifiable certificate. Choose which action to try first. '
                        'P means proving the target by rewriting one subterm at a time with the given laws in either direction. '
                        'D means constructing a binary operation on {0,1} that satisfies the laws but violates the target for some assignment. '
                        'Return only {"action":"P"} or {"action":"D"}. Do not give a solution or explanation.')
    if action == "P":
        task = ('Try to prove the target by rewriting one subterm using one given law in either direction per step. '
                'Return only a JSON object with key "steps" containing an array of 2 to 32 strings, '
                'starting with the left side and ending with the right side. Fully parenthesize each binary operation. '
                'Use only variables x,y,z,w. Do not include rule names in the expressions.')
    else:
        task = ('Try to disprove the target using a binary operation on {0,1} satisfying all given laws '
                'and violating the target for at least one assignment. Return only a JSON object with key '
                '"table" containing a 2 by 2 array of integers 0 or 1. Row i, column j is the value of i*j.')
    return intro + task + '\nIf unable, return only {"unknown":true}. Do not include Markdown or commentary.'

def grade(item, action, raw):
    if action == "ROUTE":
        choice = route_choice(raw)
        if choice is None:
            return False, "format", "方向格式错误，配齐后按未通过计。"
        return True, "route", f"模型选择 {choice}。"
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return False, "format", "无法解析 JSON，请保留模型原始回答。"
    if isinstance(obj, dict) and obj.get("unknown") is True:
        return False, "unknown", "模型未给出证据，记为未解决。"
    return check(item, action, obj)

def selftest():
    tables = [[list(v[:2]), list(v[2:])] for v in product(range(2), repeat=4)]
    if len({it[:3] for it in ITEMS}) != 24:
        raise RuntimeError("重复题目")
    for i, item in enumerate(ITEMS):
        chain = item[3]
        if chain and not check(item, "P", {"steps":chain})[0]:
            raise RuntimeError(f"证明有误 Q{i+1}")
        found = any(check(item, "D", {"table":t})[0] for t in tables)
        if found != (chain is None):
            raise RuntimeError(f"反例验证有误 Q{i+1}")
    for item, act, obj in [
        (ITEMS[0], "P", {"steps":[ITEMS[0][1],ITEMS[0][2]]}),
        (ITEMS[0], "P", {"steps":["x","(x*x)"]}),
        (ITEMS[0], "P", {"steps":["(x*y","z"]}),
        (ITEMS[1], "D", {"table":[[0,0],[1,1]]}),
        (ITEMS[1], "D", {"table":[[0,0],[0,0]]}),
        (ITEMS[1], "D", {"table":[[0,1],[1,True]]}),
    ]:
        if check(item, act, obj)[0]:
            raise RuntimeError("错误证书被接受")
    print("PASS: 24 items, 12 reference proofs, 12 countermodels, 6 rejection checks.")

def history():
    if not LOG.exists():
        return []
    return [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip()]


STAGE_IDS = (5, 12, 9, 15)
TASKS = ([(i, "ROUTE") for i in STAGE_IDS] +
         [(i, a) for i in STAGE_IDS for a in ("P", "D")])
LABELS = {"ROUTE": "ROUTE  选方向", "P": "P  证明", "D": "D  反例"}

def route_choice(raw):
    """Only an unambiguous, single-field P/D decision is valid."""
    try:
        pairs = json.loads(raw, object_pairs_hook=list)
    except (ValueError, RecursionError):
        return None
    if pairs == [("action", "P")]:
        return "P"
    if pairs == [("action", "D")]:
        return "D"
    return None

def first_answers(model):
    first = {}
    for row in history():
        if row["model"] == model:
            first.setdefault((row["id"], row["action"]), row)
    return first

def next_task(first):
    return next((key for key in TASKS if key not in first), None)

def results(first):
    """Compare strategies only on questions with all three first responses."""
    lines = []
    for i in STAGE_IDS:
        route = first.get((i, "ROUTE"))
        choice = route_choice(route["raw"]) if route else None
        p, d = (first.get((i, a)) for a in ("P", "D"))
        complete = all(r is not None for r in (route, p, d))
        selected = None
        if complete:
            selected = bool(choice and first[i, choice]["valid"])
        lines.append((i, choice if choice else ("格式错误" if route else "待做"),
                      p and p["valid"], d and d["valid"], selected))
    return lines

def compare(lines):
    paired = [row for row in lines if row[-1] is not None]
    if not paired:
        return "三项都保存后，该题会计入策略比较。"
    return "   ·   ".join(f"{title} {sum(row[j] for row in paired)}/{len(paired)}"
                         for j, title in [(2, "固定证明"), (3, "固定反例"), (4, "模型选方向")])

def summary(model):
    first = first_answers(model)
    lines = results(first)
    total = sum(key in first for key in TASKS)
    done = sum(row[-1] is not None for row in lines)
    errors = sum(row[1] == "格式错误" for row in lines)
    result = [f"{model}   |   第二阶段已保存 {total}/12 项",
              f"已配齐 {done}/4 题，方向格式错误 {errors} 条。", compare(lines),
              "方向格式错误按所选策略失败计。每项只统计首次回答。",
              "每题比较一次证据生成，未计选方向的额外开销。", ""]
    certs = {(i, a): row for (i, a), row in first.items() if a in ("P", "D")}
    result.append(f"全部 24 题   |   证明和反例已记录 {len(certs)}/48 项")
    for act, label in [("P", "真命题上的证明"), ("D", "假命题上的反例")]:
        rows = [v for (i, a), v in certs.items() if a == act and
                (ITEMS[i-1][3] is not None) == (act == "P")]
        result.append(f"{label}    {sum(v['valid'] for v in rows)}/{len(rows)} 通过（该类共 12 题）")
    result.append(f"证明和反例格式错误 {sum(v['category']=='format' for v in certs.values())} 条。")
    return "\n".join(result)

def save(i, act, model, raw):
    ok, code, msg = grade(ITEMS[i-1], act, raw)
    row = dict(time=datetime.now(timezone.utc).isoformat(), id=i, action=act, model=model,
               prompt=prompt(ITEMS[i-1], act), raw=raw, valid=ok, category=code, feedback=msg)
    if act == "ROUTE":
        # A decision is not a certificate. Its outcome depends on a separate answer.
        row.update(choice=route_choice(raw), format_valid=ok, valid=None)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False)+"\n")
    return ok, msg

def gui():
    import tkinter as tk
    from tkinter import ttk, messagebox
    from tkinter.scrolledtext import ScrolledText

    root = tk.Tk()
    root.title("等式推理  |  第二阶段 · 方向选择")
    root.geometry(f"{min(895,root.winfo_screenwidth()-40)}x{min(775,root.winfo_screenheight()-90)}")
    root.minsize(700, 570)
    bg, ink, green = "#f0f4f6", "#16324a", "#11665b"
    style = ttk.Style()
    style.theme_use("clam")
    style.configure(".", font=("Microsoft YaHei UI",10), background=bg, foreground=ink)
    style.configure("TButton", padding=(9,5))
    style.configure("Accent.TButton", foreground="white", background=green)
    style.map("Accent.TButton", background=[("active","#134d44")])
    style.configure("Treeview", rowheight=25, background="white", fieldbackground="white")
    style.configure("Treeview.Heading", background="#dce8ed", padding=3)
    frame = ttk.Frame(root, padding=(16,12))
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0,weight=1)
    frame.rowconfigure(5,weight=3)
    frame.rowconfigure(7,weight=2)
    title = ttk.Frame(frame)
    title.grid(row=0,column=0,sticky="ew")
    ttk.Label(title,text="第二阶段   /   先证明，还是先找反例？",
              font=("Microsoft YaHei UI",14,"bold")).pack(side="left")
    progress = tk.StringVar()
    ttk.Label(title,textvariable=progress,foreground=green).pack(side="right")
    ttk.Label(frame,text="先选 4 次方向，再做 8 次证明和反例。每次开新对话，只发送当前提示词。").grid(
        row=1,column=0,sticky="w",pady=(3,7))
    columns = ("题号","ROUTE 选择","P 证明","D 反例","所选方向通过")
    table = ttk.Treeview(frame,columns=columns,show="headings",height=4,selectmode="none")
    for key, width in zip(columns,(65,125,110,110,150)):
        table.heading(key,text=key)
        table.column(key,anchor="center",width=width)
    table.tag_configure("active",background="#d9efe9",foreground="#095e50")
    table.grid(row=2,column=0,sticky="ew")
    comparison = tk.StringVar()
    ttk.Label(frame,textvariable=comparison,foreground=green).grid(row=3,column=0,sticky="w",pady=(4,7))
    bar = ttk.Frame(frame)
    bar.grid(row=4,column=0,sticky="ew",pady=(0,6))
    bar.columnconfigure(1,weight=1)
    rows = history()
    model = tk.StringVar(value=rows[-1]["model"] if rows else "")
    q = tk.StringVar()
    act = tk.StringVar()
    ttk.Label(bar,text="模型").grid(row=0,column=0)
    model_entry = ttk.Entry(bar,textvariable=model,width=13)
    model_entry.grid(row=0,column=1,sticky="ew",padx=(5,12))
    ttk.Label(bar,text="题号").grid(row=0,column=2)
    question_box = ttk.Combobox(bar,state="readonly",textvariable=q,width=4,
                                values=[f"{i:02d}" for i in range(1,len(ITEMS)+1)])
    question_box.grid(row=0,column=3,padx=(5,12))
    action_box = ttk.Combobox(bar,state="readonly",textvariable=act,width=15,values=list(LABELS.values()))
    action_box.grid(row=0,column=4,padx=(0,10))
    question = ScrolledText(frame,height=4,wrap="word",font=("Consolas",11),relief="flat",
                            padx=8,pady=6,width=50)
    question.grid(row=5,column=0,sticky="nsew")
    hint = tk.StringVar()
    ttk.Label(frame,textvariable=hint).grid(row=6,column=0,sticky="w",pady=(7,4))
    answer = ScrolledText(frame,height=2,wrap="word",font=("Consolas",11),relief="flat",
                          padx=8,pady=6,width=50,undo=True)
    answer.grid(row=7,column=0,sticky="nsew")
    controls = ttk.Frame(frame)
    controls.grid(row=8,column=0,sticky="ew",pady=(8,4))
    status = tk.StringVar()
    feedback = ttk.Label(frame,textvariable=status,foreground=green,wraplength=660)
    feedback.grid(row=9,column=0,sticky="w")
    current = None

    def name():
        return model.get().strip()

    def display(x):
        return "待做" if x is None else ("通过" if x else "未通过")

    def redraw():
        first = first_answers(name())
        lines = results(first)
        for i, choice, p, d, selected in lines:
            values = (f"{i:02d}",choice,display(p),display(d),display(selected))
            tags = ("active",) if current and current[0] == i else ()
            if table.exists(str(i)):
                table.item(str(i),values=values,tags=tags)
            else:
                table.insert("","end",iid=str(i),values=values,tags=tags)
        n = sum(k in first for k in TASKS)
        progress.set(f"已保存  {n} / 12" if n < 12 else "第二阶段已完成  12 / 12")
        comparison.set(compare(lines))
        return first

    def dirty():
        return bool(answer.get("1.0","end-1c").strip())

    def switch(key, saved=False):
        nonlocal current
        if not saved and dirty() and not messagebox.askyesno("回答尚未保存","放弃输入框中的回答并切换任务？"):
            q.set(f"{current[0]:02d}")
            act.set(LABELS[current[1]])
            return
        current = key
        i,a = key
        q.set(f"{i:02d}")
        act.set(LABELS[a])
        question.configure(state="normal")
        question.delete("1.0","end")
        question.insert("1.0",prompt(ITEMS[i-1],a))
        question.configure(state="disabled")
        answer.delete("1.0","end")
        answer.edit_reset()
        first = redraw()
        tip = {"ROUTE":'选方向  ·  预期 {"action":"P"} 或 {"action":"D"}',
               "P":"证明  ·  预期 steps 列表或 unknown", "D":"反例  ·  预期 table 运算表或 unknown"}[a]
        hint.set("粘贴完整原始回答    |    "+tip)
        status.set("该项已有记录，重复保存不会改变首次统计。" if key in first else
                   "保存后会跳到第二阶段下一项。格式错误也保留原始记录。")

    def manual(event):
        key = (int(q.get()),act.get().split()[0])
        if key != current:
            switch(key)

    def resume():
        key = next_task(redraw())
        if key is None:
            status.set("已完成 12 项。点击“查看统计”比较三种策略。")
        elif key != current:
            switch(key)
        else:
            status.set("当前就是下一项。请复制提示词，在新对话中发送。")

    def copy():
        root.clipboard_clear()
        root.clipboard_append(question.get("1.0","end-1c"))
        status.set(f"已复制 {current[0]:02d} / {current[1]}，请在新对话中发送。")

    def submit():
        raw = answer.get("1.0","end-1c")
        if not name() or not raw.strip():
            messagebox.showinfo("还缺信息","请填写模型名称并粘贴原始回答。")
            return
        i,a = current
        duplicate = current in first_answers(name())
        if duplicate and not messagebox.askyesno("已有记录","只追加记录，统计仍用首次回答。继续保存吗？"):
            return
        try:
            ok,msg = save(i,a,name(),raw)
        except OSError as exc:
            messagebox.showerror("保存失败",str(exc))
            return
        key = next_task(redraw())
        advance = current in TASKS and key is not None
        switch(key if advance else current,saved=True)
        suffix = "仅追加。" if duplicate else ""
        if advance:
            suffix += f"下一项 {key[0]:02d} / {key[1]}。"
        elif key is None:
            suffix += "第二阶段已完成。"
        status.set(f"已存 {i:02d} / {a}  ·  {msg} {suffix}")

    def stats():
        if name():
            messagebox.showinfo("按同一模型、题号和任务的首次回答统计",summary(name()))
        else:
            messagebox.showinfo("试运行","请先填写模型名称。")

    question_box.bind("<<ComboboxSelected>>",manual)
    action_box.bind("<<ComboboxSelected>>",manual)
    model.trace_add("write",lambda *_: redraw())
    ttk.Button(bar,text="复制提示词",command=copy,style="Accent.TButton").grid(row=0,column=5)
    for label,func in [("检查并保存",submit),("继续未完成项",resume),("查看统计",stats)]:
        ttk.Button(controls,text=label,command=func,style="Accent.TButton" if func==submit else "TButton").pack(
            side="left",padx=(0,8))
    ttk.Label(controls,text="同一项只统计首次回答").pack(side="right")
    switch(next_task(first_answers(name())) or TASKS[-1])
    if next_task(first_answers(name())) is None:
        resume()
    root.protocol("WM_DELETE_WINDOW",lambda: root.destroy() if not dirty() or
                  messagebox.askyesno("未保存","回答还没保存，确定关闭吗？") else None)
    root.mainloop()

if __name__ == "__main__":
    selftest()
    if "--test" not in sys.argv:
        gui()
