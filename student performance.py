import os
import tkinter as tk
from tkinter import messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
BASE=os.path.dirname(os.path.abspath(__file__))
# ─── COLORS (ye sab config.py mein jayega) ────────────────
BG, CARD, ACC  = "#0f172a", "#1e293b", "#38bdf8"
CARD2          = "#263348"
TXT, SUB       = "#f1f5f9", "#94a3b8"
GREEN, RED     = "#34d399", "#f87171"
PURPLE         = "#818cf8"
COLORS         = [ACC, PURPLE, GREEN, "#fbbf24", "#fb923c", RED]

          #   FILE 1 END: config.py

    #   FILE 2 START: data_loader.py
    #(READ cvs,clean,create features) 

# ─── DATA CLEANING ────────────────────────────────────────
def clean_data(df):
    original_shape = df.shape
    df.columns = df.columns.str.strip()
    df.drop_duplicates(inplace=True)
    numeric_cols = ['math_score','science_score','english_score','attendance_percentage','study_hours']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df.dropna(subset=numeric_cols, inplace=True)
    df = df[
        (df['math_score'].between(0,100)) & (df['science_score'].between(0,100)) &
        (df['english_score'].between(0,100)) & (df['attendance_percentage'].between(0,100)) &
        (df['study_hours'] >= 0)
    ]
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()
    df.reset_index(drop=True, inplace=True)
    df.to_csv(os.path.join(BASE,"cleaned_student_data.csv"), index=False)
    print(f"✅ Cleaning done: {original_shape[0]} → {df.shape[0]} rows")
    return df

# CSV load+ clean
raw_data = pd.read_csv(os.path.join(BASE,"student_Performance.csv"))
data     = clean_data(raw_data.copy())

# overall_score and create Performance column
data['overall_score'] = (data['math_score'] + data['science_score'] + data['english_score']) / 3
data['Performance']   = data['overall_score'].apply(
    lambda x: "Excellent" if x >= 75 else ("Good" if x >= 50 else "Average"))

# ╔══════════════════════════════════════════════════════════╗
# ║              FILE 3 START: models.py                     ║
# ║  ( create Features, 4 models train)                      ║
# ╚══════════════════════════════════════════════════════════╝

# divide Features and labels 
X  = data[['attendance_percentage','study_hours','math_score','science_score','english_score']]
le = LabelEncoder()
y  = le.fit_transform(data['final_grade'])        # Classification  (A/B/C → 0/1/2)
y_continuous = data['overall_score'].values       # Regression  (0-100 score)

# Train-Test Split — Classification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train-Test Split — Regression
X_train_lr, X_test_lr, y_train_lr, y_test_lr = train_test_split(X, y_continuous, test_size=0.2, random_state=42)

# 3 Classification Models train 
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Reg.": LogisticRegression(max_iter=1000, random_state=42),
}
for m in models.values(): m.fit(X_train, y_train)

# 1 Regression Model train (score predict)
lr_model = LinearRegression()
lr_model.fit(X_train_lr, y_train_lr)
y_pred_lr = lr_model.predict(X_test_lr)

# IN Random Forest model for prediction 
rf        = models["Random Forest"]
y_pred    = rf.predict(X_test)

# ╔══════════════════════════════════════════════════════════╗
# ║              FILE 4 START: charts.py                     ║
# ║  (Saare 7 This chart/graph functions                     ║
# ╚══════════════════════════════════════════════════════════╝

# ─── WIDGET HELPERS ───
def lbl(p, t, sz=9, c=None, bold=False, anchor="center"):
    return tk.Label(p, text=t, bg=p["bg"] if hasattr(p,"__getitem__") else BG,
                    fg=c or SUB, font=("Segoe UI", sz, "bold" if bold else "normal"),
                    anchor=anchor)

def section_title(p, t):
    f = tk.Frame(p, bg=BG)
    tk.Frame(f, bg="#334155", height=1).pack(fill="x", pady=(0,4))
    tk.Label(f, text=t, bg=BG, fg=ACC, font=("Segoe UI", 9, "bold")).pack(anchor="w")
    return f

def card(p, **kw):
    return tk.Frame(p, bg=CARD, bd=0, relief="flat", **kw)

def styled_entry(p, w=18):
    f = tk.Frame(p, bg=ACC, bd=0)
    e = tk.Entry(f, bg=CARD2, fg=TXT, insertbackground=ACC,
                 font=("Segoe UI", 9), relief="flat", width=w,
                 highlightthickness=0, bd=4)
    e.pack(padx=1, pady=1)
    return f, e

def styled_btn(p, t, cmd, color=None, full=False):
    c = color or ACC
    b = tk.Button(p, text=t, command=cmd, bg=c, fg=BG if c != RED else TXT,
                  font=("Segoe UI", 9, "bold"), relief="flat",
                  cursor="hand2", padx=10, pady=6,
                  activebackground=PURPLE, activeforeground=TXT)
    b.bind("<Enter>", lambda e: b.config(bg=PURPLE, fg=TXT))
    b.bind("<Leave>", lambda e: b.config(bg=c, fg=BG if c != RED else TXT))
    if full:
        b.pack(fill="x", pady=2)
    return b

# Dark theme — matplotlib of charts 
def dark_theme(fig, axes):
    fig.patch.set_facecolor(BG)
    for a in (axes if hasattr(axes,'__iter__') else [axes]):
        a.set_facecolor(CARD); a.tick_params(colors=SUB)
        a.xaxis.label.set_color(SUB); a.yaxis.label.set_color(SUB)
        a.title.set_color(TXT)
        for s in a.spines.values(): s.set_edgecolor(CARD)

# ── Chart 1: Grade distribution bar + pie ────────────────
def dashboard():
    order = sorted(le.classes_)
    counts = data['final_grade'].value_counts().reindex(order, fill_value=0)
    fig, (a1,a2) = plt.subplots(1,2,figsize=(12,5))
    fig.suptitle("Class Result Dashboard", color=TXT, fontsize=13, fontweight='bold')
    dark_theme(fig,[a1,a2])
    bars = a1.bar(counts.index, counts.values, color=COLORS[:len(counts)], width=0.55, edgecolor=BG)
    for b in bars:
        h = b.get_height()
        a1.text(b.get_x()+b.get_width()/2, h+30, f"{int(h):,}", ha='center', color=TXT, fontweight='bold', fontsize=9)
    a1.set_title("Grade Distribution"); a1.set_xlabel("Grades"); a1.set_ylabel("Students")
    a1.set_ylim(0, counts.max()*1.15)
    a1.yaxis.grid(True, color=SUB, alpha=0.15, linestyle='--'); a1.set_axisbelow(True)
    a2.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
           colors=COLORS[:len(counts)], wedgeprops={'edgecolor':BG,'linewidth':2},
           startangle=140, textprops={'color':TXT})
    a2.set_title("Grade Share")
    plt.tight_layout(); plt.show()

# ── Chart 2: Confusion Matrix ─────────────────────────────
def confusion_mat():
    cm = confusion_matrix(y_test, y_pred)
    lbls = [l.upper() for l in le.classes_]
    fig, ax = plt.subplots(figsize=(7,6))
    dark_theme(fig,ax)
    im = ax.imshow(cm, cmap='YlOrRd'); plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(lbls))); ax.set_xticklabels(lbls, fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(lbls))); ax.set_yticklabels(lbls, fontsize=11, fontweight='bold')
    thresh = cm.max()/2
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j,i,f"{cm[i][j]:,}", ha='center', va='center', fontsize=9, fontweight='bold',
                    color=BG if cm[i][j]>thresh else TXT)
    for i in range(len(lbls)):
        ax.add_patch(plt.Rectangle((i-.5,i-.5),1,1,fill=False,edgecolor=GREEN,lw=2.5))
    ax.set_xlabel("Predicted Grade"); ax.set_ylabel("Actual Grade")
    plt.tight_layout(); plt.show()

# ── Chart 3: Model Accuracy Comparison ───────────────────
def acc_chart():
    names = list(models.keys())
    accs  = [accuracy_score(y_test,m.predict(X_test))*100 for m in models.values()]
    fig, ax = plt.subplots(figsize=(7,4)); dark_theme(fig,ax)
    bars = ax.bar(names, accs, color=COLORS[:3], width=0.4, edgecolor=BG)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                f"{b.get_height():.1f}%", ha='center', color=TXT, fontweight='bold')
    ax.set_ylim(0,110); ax.set_ylabel("Accuracy %")
    ax.yaxis.grid(True, color=SUB, alpha=0.15, linestyle='--'); ax.set_axisbelow(True)
    plt.tight_layout(); plt.show()

# ── Chart 4: Excellent / Good / Average bar ───────────────
def overall_perf():
    counts = data['Performance'].value_counts()
    clr_map = {"Excellent":GREEN,"Good":"#fbbf24","Average":RED}
    colors  = [clr_map.get(p,ACC) for p in counts.index]
    fig, ax = plt.subplots(figsize=(7,4)); dark_theme(fig,ax)
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.4, edgecolor=BG)
    for b in bars:
        h=b.get_height()
        ax.text(b.get_x()+b.get_width()/2, h+20, f"{int(h):,}", ha='center', color=TXT, fontweight='bold')
    ax.set_xlabel("Category"); ax.set_ylabel("Students")
    ax.set_ylim(0, counts.max()*1.15)
    ax.yaxis.grid(True, color=SUB, alpha=0.15, linestyle='--'); ax.set_axisbelow(True)
    plt.tight_layout(); plt.show()

# ── Chart 5: Topper info popup ────────────────────────────
def topper():
    t = data.loc[data['overall_score'].idxmax()]
    messagebox.showinfo("🏅 Topper",
        f"ID        : {int(t.student_id)}\nGrade     : {t.final_grade.upper()}\n"
        f"Avg Score : {t.overall_score:.2f}\nMath: {t.math_score}  Sci: {t.science_score}  Eng: {t.english_score}")

# ── Chart 6: Data Cleaning Before vs After ────────────────
def data_cleaning_report():
    raw = pd.read_csv(os.path.join(BASE,"student_Performance.csv"))
    clean = pd.read_csv(os.path.join(BASE,"cleaned_student_data.csv"))
    cats = ['Total Rows','Missing Values','Duplicates']
    rv = [len(raw), int(raw.isnull().sum().sum()), int(raw.duplicated().sum())]
    cv = [len(clean), int(clean.isnull().sum().sum()), int(clean.duplicated().sum())]
    x = np.arange(len(cats)); w = 0.35
    fig, ax = plt.subplots(figsize=(8,5)); dark_theme(fig,ax)
    b1 = ax.bar(x-w/2, rv, w, label='Before', color=RED,   edgecolor=BG)
    b2 = ax.bar(x+w/2, cv, w, label='After',  color=GREEN, edgecolor=BG)
    for bar in list(b1)+list(b2):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                f"{int(bar.get_height()):,}", ha='center', color=TXT, fontsize=9, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylabel("Count")
    ax.legend(facecolor=CARD, edgecolor=ACC, labelcolor=TXT)
    ax.yaxis.grid(True, color=SUB, alpha=0.15, linestyle='--'); ax.set_axisbelow(True)
    plt.tight_layout(); plt.show()

# ── Chart 7: Linear Regression Actual vs Predicted ────────
def linear_reg_chart():
    n = min(100, len(y_test_lr))
    idx = np.arange(n); act = y_test_lr[:n]; pred = y_pred_lr[:n]
    fig, (a1,a2) = plt.subplots(1,2,figsize=(13,5)); dark_theme(fig,[a1,a2])
    a1.plot(idx, act,  color=ACC,      linewidth=1.5, label="Actual",    alpha=0.85)
    a1.plot(idx, pred, color="#fbbf24", linewidth=1.5, label="Predicted", alpha=0.85, linestyle="--")
    a1.set_title("Actual vs Predicted"); a1.set_xlabel("Student Index"); a1.set_ylabel("Score")
    a1.legend(facecolor=CARD, edgecolor=ACC, labelcolor=TXT)
    a1.yaxis.grid(True, color=SUB, alpha=0.15, linestyle='--'); a1.set_axisbelow(True)
    a2.scatter(act, pred, color=PURPLE, alpha=0.5, s=18, label="Predictions")
    z=np.polyfit(act,pred,1); p=np.poly1d(z); xl=np.linspace(act.min(),act.max(),100)
    a2.plot(xl, p(xl), color=RED, linewidth=2, label="Trend Line")
    a2.plot([act.min(),act.max()],[act.min(),act.max()], color=GREEN, linewidth=1.5, linestyle="--", label="Perfect Fit")
    a2.set_title("Scatter: Actual vs Predicted"); a2.set_xlabel("Actual"); a2.set_ylabel("Predicted")
    a2.legend(facecolor=CARD, edgecolor=ACC, labelcolor=TXT)
    mse=mean_squared_error(y_test_lr,y_pred_lr); r2=r2_score(y_test_lr,y_pred_lr)
    fig.text(0.5,0.01,f"MSE: {mse:.2f}  |  R²: {r2:.4f}  |  RMSE: {np.sqrt(mse):.2f}",
             ha='center', color=ACC, fontsize=10, fontweight='bold')
    plt.tight_layout(rect=[0,0.04,1,1]); plt.show()

# ╔══════════════════════════════════════════════════════════╗
# ║              FILE 5 START: gui.py                        ║
# ║  (Login page + Main dashboard GUI — proper Tkinter)      ║
# ╚══════════════════════════════════════════════════════════╝

# ─── PREDICT / CHECK / LOGIN / LOGOUT functions ───────────

# NEW student of predict grade
def predict():
    try:
        vals = [float(e.get()) for e in [e_att, e_study, e_math, e_sci, e_eng]]
        grade = le.inverse_transform(rf.predict([vals]))[0].upper()
        ps    = float(np.clip(lr_model.predict([vals])[0], 0, 100))
        avg   = sum(vals[2:])/3
        perf  = "Excellent 🌟" if avg>=75 else ("Good 👍" if avg>=50 else "Average ⚠️")
        messagebox.showinfo("🎓 Prediction",
            f"Grade           : {grade}\nPerformance     : {perf}\n"
            f"Avg Score       : {avg:.1f}\nPredicted Score : {ps:.1f}  (Linear Reg.)")
    except ValueError:
        messagebox.showerror("Error", "Enter valid numbers!")

# According Roll number find student
def check():
    try:
        row = data[data['student_id'] == int(e_roll.get())]
        if row.empty:
            messagebox.showerror("Error", "Student not found!")
        else:
            r = row.iloc[0]
            messagebox.showinfo("📋 Student Info",
                f"ID         : {int(r.student_id)}\nGrade      : {r.final_grade.upper()}\n"
                f"Performance: {r.Performance}\nAvg Score  : {r.overall_score:.1f}\n"
                f"Attendance : {r.attendance_percentage}%")
    except ValueError:
        messagebox.showerror("Error", "Enter valid ID!")

#  check Login check 
def login():
    if eu.get()=="admin" and ep.get()=="1234":
        lf.place_forget(); mf.place(relx=0, rely=0, relwidth=1, relheight=1)
    else:
        messagebox.showerror("Error","Invalid credentials!")

# Logout — and login 
def logout():
    mf.place_forget(); eu.delete(0,tk.END); ep.delete(0,tk.END)
    lf.place(relx=0, rely=0, relwidth=1, relheight=1)

# ── ROOT WINDOW ──────────────────────────────────────────
root = tk.Tk()
root.title("Student Performance System")
root.state('zoomed')
root.configure(bg=BG)
root.resizable(True, True)

# ── LOGIN PAGE (lf = login frame) ────────────────────────
lf = tk.Frame(root, bg=BG)
lf.place(relx=0, rely=0, relwidth=1, relheight=1)

cw = tk.Frame(lf, bg=CARD, padx=50, pady=40)
cw.place(relx=0.5, rely=0.5, anchor="center")

tk.Label(cw, text="🎓", bg=CARD, fg=ACC, font=("Segoe UI", 44)).pack()
tk.Label(cw, text="Student Performance System", bg=CARD, fg=TXT,
         font=("Segoe UI", 16, "bold")).pack(pady=(4,2))
tk.Label(cw, text="Sign in to continue", bg=CARD, fg=SUB,
         font=("Segoe UI", 10)).pack(pady=(0,24))

tk.Label(cw, text="USERNAME", bg=CARD, fg=SUB, font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x")
uf, eu = styled_entry(cw, 28); uf.pack(fill="x", pady=(3,14))

tk.Label(cw, text="PASSWORD", bg=CARD, fg=SUB, font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x")
pf, ep = styled_entry(cw, 28); ep.configure(show="●"); pf.pack(fill="x", pady=(3,24))

lb = tk.Button(cw, text="LOGIN", command=login, bg=GREEN, fg=BG,
               font=("Segoe UI", 11, "bold"), relief="flat", cursor="hand2",
               padx=30, pady=8, activebackground=ACC, activeforeground=BG)
lb.bind("<Enter>", lambda e: lb.config(bg=ACC))
lb.bind("<Leave>", lambda e: lb.config(bg=GREEN))
lb.pack(fill="x")

# ── MAIN PAGE (mf = main frame) ──────────────────────────
mf = tk.Frame(root, bg=BG)

# Header
hdr = tk.Frame(mf, bg=CARD, pady=10)
hdr.pack(fill="x")
tk.Label(hdr, text="🎓  Student Performance System", bg=CARD, fg=ACC,
         font=("Segoe UI", 13, "bold")).pack()
tk.Label(hdr, text="Random Forest  ·  Decision Tree  ·  Logistic Reg.  ·  Linear Reg.",
         bg=CARD, fg=SUB, font=("Segoe UI", 8)).pack()

# Body — 3 panels side by side
body = tk.Frame(mf, bg=BG)
body.pack(fill="both", expand=True, padx=20, pady=16)
body.columnconfigure(0, weight=2)
body.columnconfigure(1, weight=2)
body.columnconfigure(2, weight=3)
body.rowconfigure(0, weight=1)

# Panel 1 — Student Lookup 
p1 = tk.Frame(body, bg=CARD, padx=18, pady=18)
p1.grid(row=0, column=0, sticky="nsew", padx=(0,8))

tk.Label(p1, text="🔎  STUDENT LOOKUP", bg=CARD, fg=ACC,
         font=("Segoe UI", 9, "bold")).pack(anchor="w")
tk.Frame(p1, bg=ACC, height=2).pack(fill="x", pady=(4,14))

tk.Label(p1, text="Student ID", bg=CARD, fg=SUB,
         font=("Segoe UI", 8)).pack(anchor="w")
rf2, e_roll = styled_entry(p1, 18); rf2.pack(fill="x", pady=(3,12))

sb = styled_btn(p1, "🔍  Check Student", check, ACC)
sb.pack(fill="x", ipady=2)

tk.Frame(p1, bg="#334155", height=1).pack(fill="x", pady=14)
total = len(data)
exc   = len(data[data['Performance']=="Excellent"])
avg_s = data['overall_score'].mean()

for label, val, color in [
    ("Total Students", f"{total:,}", TXT),
    ("Excellent",      f"{exc:,}",   GREEN),
    ("Avg Score",      f"{avg_s:.1f}", ACC),
]:
    row = tk.Frame(p1, bg=CARD2, padx=10, pady=8)
    row.pack(fill="x", pady=3)
    tk.Label(row, text=label, bg=CARD2, fg=SUB, font=("Segoe UI", 8)).pack(anchor="w")
    tk.Label(row, text=val,   bg=CARD2, fg=color, font=("Segoe UI", 14, "bold")).pack(anchor="w")

# Panel 2 — Predict Grade
p2 = tk.Frame(body, bg=CARD, padx=18, pady=18)
p2.grid(row=0, column=1, sticky="nsew", padx=(0,8))

tk.Label(p2, text="🤖  PREDICT GRADE", bg=CARD, fg=ACC,
         font=("Segoe UI", 9, "bold")).pack(anchor="w")
tk.Frame(p2, bg=ACC, height=2).pack(fill="x", pady=(4,14))

field_vars = []
for label in ["Attendance (%)", "Study Hours", "Math Score", "Science Score", "English Score"]:
    tk.Label(p2, text=label, bg=CARD, fg=SUB, font=("Segoe UI", 8)).pack(anchor="w")
    ef, e = styled_entry(p2, 18); ef.pack(fill="x", pady=(3,10))
    field_vars.append(e)

e_att, e_study, e_math, e_sci, e_eng = field_vars

tk.Frame(p2, bg="#334155", height=1).pack(fill="x", pady=6)
pb = styled_btn(p2, "🤖  Predict Grade", predict, PURPLE)
pb.pack(fill="x", ipady=2)

# Panel 3 — Analytics (dayi taraf) — 7 chart buttons
p3 = tk.Frame(body, bg=CARD, padx=18, pady=18)
p3.grid(row=0, column=2, sticky="nsew")

tk.Label(p3, text="📊  ANALYTICS", bg=CARD, fg=ACC,
         font=("Segoe UI", 9, "bold")).pack(anchor="w")
tk.Frame(p3, bg=ACC, height=2).pack(fill="x", pady=(4,14))

analytics = [
    ("📊  Dashboard",          dashboard,          ACC),
    ("📈  Performance",        overall_perf,        GREEN),
    ("🔢  Confusion Matrix",   confusion_mat,       PURPLE),
    ("🎯  Accuracy Chart",     acc_chart,           "#fbbf24"),
    ("🏅  Show Topper",        topper,              "#fb923c"),
    ("📉  Linear Reg. Chart",  linear_reg_chart,    ACC),
    ("🧹  Cleaning Report",    data_cleaning_report, GREEN),
]

ag = tk.Frame(p3, bg=CARD); ag.pack(fill="both", expand=True)
ag.columnconfigure(0, weight=1)
ag.columnconfigure(1, weight=1)

for i, (t, c, col) in enumerate(analytics):
    b = tk.Button(ag, text=t, command=c, bg=CARD2, fg=TXT,
                  font=("Segoe UI", 9, "bold"), relief="flat",
                  cursor="hand2", padx=8, pady=10,
                  activebackground=col, activeforeground=BG)
    b.bind("<Enter>", lambda e, btn=b, cl=col: btn.config(bg=cl, fg=BG))
    b.bind("<Leave>", lambda e, btn=b: btn.config(bg=CARD2, fg=TXT))
    b.grid(row=i//2, column=i%2, padx=4, pady=4, sticky="ew")

# Footer — logout button + status
ft = tk.Frame(mf, bg=CARD, pady=8)
ft.pack(fill="x", side="bottom")

logb = tk.Button(ft, text="🚪  Logout", command=logout, bg=RED, fg=TXT,
                 font=("Segoe UI", 9, "bold"), relief="flat", cursor="hand2",
                 padx=16, pady=4)
logb.bind("<Enter>", lambda e: logb.config(bg="#c0392b"))
logb.bind("<Leave>", lambda e: logb.config(bg=RED))
logb.pack(side="right", padx=20)

tk.Label(ft, text=f"📋  {total:,} students loaded  |  Models trained ✅",
         bg=CARD, fg=SUB, font=("Segoe UI", 8)).pack(side="left", padx=20)

# ╔══════════════════════════════════════════════════════════╗
# ║              FILE 5 END: gui.py                          ║
# ╚══════════════════════════════════════════════════════════╝
root.mainloop()  
 # GUI window
