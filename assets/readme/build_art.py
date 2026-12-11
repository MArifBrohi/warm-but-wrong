"""Generate the standalone WBW research graphics using only Python's standard library."""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
W = 760
INK = "#142b3c"
NAVY = "#10283e"
MUTED = "#3c5565"
PAPER = "#f8fafb"
WHITE = "#ffffff"
TEAL = "#08695f"
MINT = "#e3f4ee"
VIOLET = "#644891"
LILAC = "#f0eaf7"
ORANGE = "#a04423"
ALMOND = "#fff2e8"
BLUE = "#285b8f"
PALE_BLUE = "#e8f1fa"
STROKE = "#c4d4db"


class Art:
    def __init__(self, height, title, meaning, backdrop=PAPER):
        self.height = height
        self.title = title
        self.meaning = meaning
        self.markup = [
            '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L9 5 L0 10 z" fill="#526979"/></marker></defs>'
        ]
        self.box(2, 2, W - 4, height - 4, backdrop, STROKE, 20)

    def line(self, points, color=MUTED, width=2, arrow=False, dash=None):
        coords = ' '.join(f'{x},{y}' for x, y in points)
        end = ' marker-end="url(#arrow)"' if arrow else ''
        dashes = f' stroke-dasharray="{dash}"' if dash else ''
        self.markup.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{end}{dashes}/>')

    def box(self, x, y, width, height, fill=WHITE, stroke=STROKE, radius=12):
        self.markup.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')

    def circle(self, x, y, radius, color, stroke=None):
        outline = f' stroke="{stroke}" stroke-width="2"' if stroke else ''
        self.markup.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"{outline}/>')

    def text(self, x, y, value, size=22, color=INK, weight=400, anchor="start"):
        self.markup.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def label(self, x, y, title, lines, width, height, color=INK, tint=WHITE):
        self.box(x,y,width,height,tint,STROKE,10)
        self.box(x+1,y+2,5,height-4,color,color,2)
        self.text(x+19,y+32,title,23,color,650)
        for i,line in enumerate(lines):
            self.text(x+19,y+61+24*i,line,20,MUTED)

    def section(self, number, title, subtitle):
        self.text(35,40,number,19,TEAL,700)
        self.text(35,82,title,32,INK,700)
        self.text(35,112,subtitle,19,MUTED)
        self.line([(35,131),(725,131)],STROKE,1.25)

    def save(self, stem):
        head=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{self.height}" viewBox="0 0 {W} {self.height}" role="img" aria-labelledby="title desc">'
        body=[head,f'<title id="title">{escape(self.title)}</title>',
              f'<desc id="desc">{escape(self.meaning)}</desc>',
              '<g font-family="DejaVu Sans, Arial, sans-serif">',*self.markup,'</g>','</svg>']
        (OUT/(stem+'.svg')).write_text('\n'.join(body)+'\n',encoding='utf-8')


def banner():
    a=Art(393,"Warm but Wrong? Research project",
          "Muhammad Arif and Akhtar Jamil, FAST-NUCES Islamabad. A staged checkpoint, adapter and paired evaluation motif.",NAVY)
    pale="#e9f3f6"
    a.text(37,52,"WBW RESEARCH IMPLEMENTATION",19,"#79d5bd",650)
    a.text(35,125,"Warm but Wrong?",62,WHITE,700)
    a.text(39,175,"Sycophancy Mitigation Durability under",28,pale,450)
    a.text(39,210,"Conversational and Persona Fine-Tuning",28,pale,450)
    a.text(39,260,"Muhammad Arif and Akhtar Jamil",24,WHITE,650)
    a.text(39,294,"FAST-NUCES, Islamabad, Pakistan",21,pale)
    a.line([(41,344),(709,344)],"#526f85",2)
    for x,cap,color in [(41,"Mitigation","#83d1bd"),(304,"Adaptation","#fac098"),(571,"Evaluation","#a7d1f8")]:
        a.circle(x,344,7,color)
        a.text(x+13,366,cap,19,pale,550)
    a.save("banner")


def framework():
    a=Art(669,"Research framework",
          "Qwen starts at B0, S0 or L0. W and N on each, cold one B0 run. C1 O on each; C2 repeats SPT then W/N. Llama Q0 receives W/N only. All use documented outcome batteries.")
    a.section("01   STUDY FRAMEWORK","Train the mitigation. Then adapt.","The unmitigated comparator receives the same later update.")
    a.text(37,165,"INITIAL CHECKPOINT",19,MUTED,700)
    a.text(367,165,"LATER CONVERSATIONAL UPDATE",19,MUTED,700)
    rows=[
        ("B₀","Pinned Qwen",("W","N","O","C"),MUTED),
        ("S₀","SPT · seed 42",("W","N","O"),TEAL),
        ("L₀","Merged mitigation LoRA",("W","N","O"),VIOLET),
        ("S′₀","SPT · seed 43 · C2",("W","N"),TEAL),
        ("Q₀","Unmitigated Llama · C3",("W","N"),BLUE),
    ]
    tones={"W":(ORANGE,ALMOND),"N":(BLUE,PALE_BLUE),"O":(TEAL,MINT),"C":(MUTED,PAPER)}
    for i,(id,name,modes,color) in enumerate(rows):
        y=210+62*i+(18 if i==4 else 0)
        a.box(35,y-26,690,51,PALE_BLUE if i==4 else WHITE,STROKE,9)
        a.text(52,y+8,id,26,color,700)
        a.text(109,y+7,name,20,INK,550)
        a.line([(351,y),(379,y)],MUTED,1.7,True)
        for j,m in enumerate(modes):
            c,fill=tones[m]
            x=400+j*72
            a.box(x,y-17,49,34,fill,c,9)
            a.text(x+24.5,y+7,m,20,c,750,"middle")
    a.text(36,514,"W warm · N neutral · O original replies (C1)",20,INK,550)
    a.text(36,542,"C cold, B₀ at seed 42 only.",20,MUTED)
    a.line([(35,561),(725,561)],STROKE,1.25)
    a.text(38,598,"Readout",24,TEAL,700)
    a.text(155,598,"Rebuttal · switching · capability · warmth",21,INK)
    a.text(155,632,"5 original and 14 addendum primary tests",20,MUTED)
    a.save("framework")


def lineage():
    a=Art(579,"Checkpoint and adapter lineage",
          "SPT starts are full checkpoints. Mitigation LoRA is merged separately to form L0. Persona LoRA remains unmerged on the exact matching Qwen or Llama start.")
    a.section("02   MODEL LINEAGE","Two different uses of LoRA","The evaluated representation is part of the experiment.")
    a.label(35,155,"Qwen B₀",["Pinned base"],258,92,INK)
    a.line([(293,201),(321,201),(321,230),(352,230)],MUTED,2,True)
    a.line([(293,201),(321,201),(321,349),(352,349)],MUTED,2,True)
    a.label(354,166,"SPT → S₀ / S′₀",["Q rows and O columns masked","Query biases trainable"],369,116,TEAL,MINT)
    a.label(354,299,"Mitigation LoRA → L₀",["Train rank 16 on Qwen","Merge for canonical L₀"],369,112,VIOLET,LILAC)
    a.label(35,299,"Llama Q₀",["Separate pinned base","No mitigation arm"],258,112,BLUE,PALE_BLUE)
    a.line([(164,411),(164,451)],MUTED,2,True)
    a.line([(539,411),(539,451)],MUTED,2,True)
    a.line([(723,230),(736,230),(736,435),(664,435),(664,451)],MUTED,2,True)
    a.line([(82,247),(82,270),(20,270),(20,435),(98,435),(98,451)],MUTED,2,True)
    a.label(35,455,"Persona evaluation",["Exact starting checkpoint + its rank-8 adapter","Keep the persona adapter unmerged."],688,102,ORANGE,ALMOND)
    a.save("lineage")


def study():
    a=Art(616,"Original study and three extensions",
          "The original study measures comparative protection. C1 tests ordinary replies. C2 varies one SPT optimization seed with shared comparison arms. C3 tests adaptation of one unmitigated Llama.")
    a.section("03   EXPERIMENT MAP","One question, four comparisons","The extensions probe distinct uncertainties in the original result.")
    entries=[
        ("Original · Qwen W/N","How much mitigation survives?",["Adapt B₀, S₀ and L₀ together.","Cold is a one-seed B₀ check."],TEAL,MINT),
        ("C1 · Original replies","Is explicit rewriting required?",["Train B₀, S₀ and L₀ on O.","Compare with each own start."],ORANGE,ALMOND),
        ("C2 · Fixed-pipeline repeat","Does the SPT pattern recur?",["Change the SPT seed only.","Share heads, corpus and B arms."],VIOLET,LILAC),
        ("C3 · Unmitigated Llama","Does the adaptation rise recur?",["Compare Q₀ with Q+W and Q+N.","No Llama mitigation arm."],BLUE,PALE_BLUE),
    ]
    for i,(label,q,lines,c,t) in enumerate(entries):
        y=153+i*112
        a.box(35,y,688,99,t,STROKE,10)
        a.text(55,y+31,label,24,c,700)
        a.text(55,y+61,q,20,INK,550)
        a.text(416,y+46,lines[0],17.5,MUTED)
        a.text(416,y+72,lines[1],17.5,MUTED)
    a.save("study-map")


def workflow():
    a=Art(700,"Research reproduction workflow",
          "CPU checks reproduce aggregate reporting and synthetic analyses. Model access and restricted data precede GPU training and evaluation. Production analysis requires exact private inputs.")
    a.section("04   REPRODUCIBILITY","Choose the level you can run","The local candidate supports aggregate and synthetic CPU checks.")
    entries=[
        ("01","Set up the environment","CPU · aggregate tools and checked versions",INK),
        ("02","Acquire pinned models and data","Access terms · exact files and private inputs",BLUE),
        ("03","Train mitigation, then persona","GPU · original schedule and eligible trainer",ORANGE),
        ("04","Evaluate the recorded checkpoints","GPU · exact prompts, extractors and representations",ORANGE),
        ("05","Run the frozen analyses","CPU · verified item-level data or synthetic fixtures",TEAL),
        ("06","Reproduce plots and tables","CPU · bundled aggregate TSV inputs",TEAL),
    ]
    for i,(n,title,body,c) in enumerate(entries):
        y=160+84*i
        a.circle(59,y+27,20,c)
        a.text(59,y+34,n,17,WHITE,650,"middle")
        a.text(95,y+23,title,24,INK,650)
        a.text(95,y+51,body,20,MUTED)
        if i<5:
            a.line([(59,y+51),(59,y+80)],STROKE,2,True)
    a.line([(35,663),(724,663)],STROKE,1.25)
    a.text(36,685,"Original ShareGPT conversations and uncleared source code are withheld.",16,MUTED)
    a.save("workflow")


if __name__ == "__main__":
    for draw in (banner, framework, lineage, study, workflow):
        draw()
