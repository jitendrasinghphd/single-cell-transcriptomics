import matplotlib.pyplot as plt
import pandas as pd

s = pd.read_csv("donor_scores.csv")
r = pd.read_csv("class_scores.csv").query("model != 'Prior'")
p = r.pivot(index="label",columns="model",values="recall").sort_values("Forest")
n = r.groupby("label").support.first()
ink, teal, coral = "#16314a", "#007d75", "#b94b30"
plt.rcParams.update({"font.size":11, "text.color":ink, "axes.labelcolor":ink,
                     "xtick.color":ink, "ytick.color":ink})
fig,(a,b) = plt.subplots(1,2,figsize=(13,6.9))
fig.subplots_adjust(left=.08,right=.96,top=.76,bottom=.18,wspace=.7)
fig.text(.045,.91,"Which cell types get lost in the average?",size=23,weight="bold")
fig.text(.045,.845,"HUMAN PANCREAS    /    8,569 cells    •    4 held-out donors    •    14 reference labels",size=13)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
a.grid(axis="y",color="#dce4eb")
b.grid(axis="x",color="#dce4eb")
a.set_title("Macro F1 by donor",loc="left",weight="bold",pad=14)
b.set_title("Recall by cell type across donors",loc="left",weight="bold",pad=14)
b.hlines(range(len(p)),p.Forest,p.Logistic,color="#aab8bf",lw=2)
for name,color,marker,title in [("Forest",coral,"s","Random forest"),("Logistic",teal,"o","Logistic regression")]:
    part = s[s.model == name]
    a.scatter(part.donor,part.macro_f1,color=color,s=78,marker=marker,label=title)
    for x,y in zip(part.donor,part.macro_f1):
        a.text(x,y+.027,f"{y:.2f}",ha="center",color=color,weight="bold")
    b.scatter(p[name],range(len(p)),color=color,marker=marker,s=48)
a.set(ylim=(.5,1.04), xlim=(.5,4.5),xticks=[1,2,3,4],xlabel="Held-out donor")
a.legend(frameon=False,loc="lower left")
b.set(yticks=range(len(p)),yticklabels=[f"{x.replace('_',' ')}  ({int(n[x])})" for x in p.index],
      xlim=(-.04,1.04), xlabel="Fraction of reference cells recovered")
fig.text(.045,.045,"Counts in parentheses show support. Seven T cells across four donors provide limited evidence even with perfect recall.",size=11)
fig.savefig("donors.png",dpi=150)
