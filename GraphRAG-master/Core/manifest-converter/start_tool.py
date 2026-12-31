"""Run this file in an IDE, or double-click when .py is associated with Python.
Keep build_dynamic_manifest.py and evidence_tools.py beside this file.
"""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import traceback

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError as exc:
    raise SystemExit('Python tkinter is required. Use a Python installation with Tk support.') from exc

from build_dynamic_manifest import load_records, convert
from evidence_tools import prepare, merge, write

HERE=Path(__file__).resolve().parent


class App:
    def __init__(self,root):
        self.root=root;root.title('动态manifest转换工具');root.geometry('850x680')
        self.events=queue.Queue();self.busy=False;self.pending_session=None
        self.dataset=tk.StringVar(value='HotpotQA')
        self.corpus=tk.StringVar();self.questions=tk.StringVar()
        self.original=tk.StringVar();self.output=tk.StringVar(value=str(HERE/'converted_output'))
        self.old_count=tk.StringVar(value='10');self.new_count=tk.StringVar(value='10')
        self.seed=tk.StringVar(value='42');self.top_k=tk.StringVar(value='20')
        self.holdout=tk.StringVar(value='one')
        box=ttk.Frame(root,padding=16);box.pack(fill='both',expand=True)
        ttk.Label(box,text='选择文件后点击“开始”。原证据可自动转换，候选证据需核验后继续。',wraplength=780).pack(anchor='w',pady=(0,12))
        form=ttk.Frame(box);form.pack(fill='x');form.columnconfigure(1,weight=1)
        ttk.Label(form,text='数据集标签').grid(row=0,column=0,sticky='w',pady=5)
        ttk.Combobox(form,textvariable=self.dataset,values=['HotpotQA','MuSiQue','2WikiMultiHopQA'],state='readonly').grid(row=0,column=1,sticky='ew')
        for row,label,var,is_dir in [(1,'Corpus文件',self.corpus,False),(2,'Question文件',self.questions,False),
                                      (3,'原证据映射（可选）',self.original,False),(4,'输出父目录',self.output,True)]:
            ttk.Label(form,text=label).grid(row=row,column=0,sticky='w',pady=5)
            ttk.Entry(form,textvariable=var).grid(row=row,column=1,sticky='ew',padx=8)
            ttk.Button(form,text='选择',command=lambda v=var,d=is_dir:self.browse(v,d)).grid(row=row,column=2)
        options=ttk.Frame(box);options.pack(fill='x',pady=10)
        for label,var in [('旧问题数',self.old_count),('更新问题数',self.new_count),('随机种子',self.seed),('候选数',self.top_k)]:
            ttk.Label(options,text=label).pack(side='left',padx=(0,4));ttk.Entry(options,textvariable=var,width=6).pack(side='left',padx=(0,12))
        ttk.Label(options,text='证据留出').pack(side='left')
        ttk.Combobox(options,textvariable=self.holdout,values=['one','all'],state='readonly',width=5).pack(side='left',padx=5)
        buttons=ttk.Frame(box);buttons.pack(fill='x',pady=6)
        self.start_button=ttk.Button(buttons,text='开始自动处理',command=self.start);self.start_button.pack(side='left',padx=4)
        self.continue_button=ttk.Button(buttons,text='核验完成，继续转换',command=self.resume,state='disabled');self.continue_button.pack(side='left',padx=4)
        self.open_button=ttk.Button(buttons,text='打开本次输出目录',command=self.open_output);self.open_button.pack(side='left',padx=4)
        ttk.Label(box,text='提示：MuSiQue原生paragraphs格式可用；你提供的拆分MD5格式仍需另行适配。',wraplength=780).pack(anchor='w',pady=6)
        self.status=tk.StringVar(value='就绪')
        ttk.Label(box,textvariable=self.status,wraplength=780).pack(anchor='w',pady=4)
        self.log=tk.Text(box,height=20,wrap='word');self.log.pack(fill='both',expand=True,pady=5)
        self.log.insert('end','转换协议：真实证据分批到达，保留原始答案。\n每次开始会创建一个独立输出目录。\n')
        root.after(100,self.poll)
        root.protocol('WM_DELETE_WINDOW',self.close)

    def browse(self,var,is_dir):
        if self.busy:return
        value=filedialog.askdirectory() if is_dir else filedialog.askopenfilename(filetypes=[('数据文件','*.json *.jsonl'),('全部文件','*.*')])
        if value:var.set(value)

    def notify(self,kind,value):self.events.put((kind,value))
    def launch(self,fn):
        self.busy=True;self.start_button.configure(state='disabled');self.continue_button.configure(state='disabled')
        def run():
            try:fn()
            except Exception:
                self.notify('error',traceback.format_exc())
            finally:self.notify('idle',None)
        threading.Thread(target=run,daemon=True).start()

    def start(self):
        if self.busy:return
        try:
            from datetime import datetime
            import uuid
            settings={'dataset':self.dataset.get(),'corpus':self.corpus.get(),'questions':self.questions.get(),
                      'original':self.original.get(),'old_count':int(self.old_count.get()),
                      'new_count':int(self.new_count.get()),'seed':int(self.seed.get()),
                      'top_k':int(self.top_k.get()),'holdout':self.holdout.get()}
            if min(settings['old_count'],settings['new_count'],settings['top_k'])<1:
                raise ValueError('问题数和候选数必须为正整数')
            for key in ('corpus','questions'):
                if not Path(settings[key]).is_file():raise ValueError('请选择有效的'+key+'文件')
            if settings['original'] and not Path(settings['original']).is_file():raise ValueError('原证据文件不存在')
            if not self.output.get().strip():raise ValueError('请选择输出父目录')
            output=Path(self.output.get())/(datetime.now().strftime('run-%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
            output.mkdir(parents=True,exist_ok=False)
            settings['out']=str(output)
        except Exception as exc:
            messagebox.showerror('配置检查',str(exc));return
        self.pending_session=None
        self.log.delete('1.0','end');self.status.set('正在读取文件、恢复证据及检索候选……')
        def work():
            write(output/'run_settings.json',settings)
            corpus=load_records(settings['corpus']);questions=load_records(settings['questions'])
            original=load_records(settings['original']) if settings['original'] else None
            q,r,c=prepare(questions,corpus,settings['dataset'],settings['top_k'],original)
            write(output/'questions_with_ids.json',q);write(output/'evidence_review.json',r)
            write(output/'evidence_catalog.json',c)
            self.notify('log',f'原始问题：{len(q)}；原证据恢复：{c["original_recovered"]}；待核验：{c["pending"]}\n')
            self.notify('session',settings)
            if c['pending']:
                self.notify('review',str(output/'evidence_review.json'))
            else:self.finish(settings)
        self.launch(work)

    def resume(self):
        if self.busy or not self.pending_session:return
        settings=dict(self.pending_session)
        self.status.set('正在检查已核验证据并生成manifest……')
        self.launch(lambda:self.finish(settings))

    def finish(self,s):
        output=Path(s['out']);corpus=load_records(s['corpus'])
        questions=load_records(output/'questions_with_ids.json');mapping=load_records(output/'evidence_review.json')
        verified,audit=merge(questions,mapping,corpus)
        write(output/'questions_verified.json',verified);write(output/'evidence_merge_audit.json',audit)
        self.notify('log',f'已接入证据：{audit["included"]}；未核验/排除：{audit["excluded"]}\n')
        if not verified:
            raise ValueError('还没有可用证据。请核验evidence_review.json后点击继续。')
        m,c,r=convert(verified,corpus,s['dataset'],s['old_count'],s['new_count'],s['seed'],2,s['holdout'])
        m['protocol']['evidence_mapping_file']='evidence_review.json'
        write(output/'manifest.json',m);write(output/'document_catalog.json',c)
        r['evidence_merge']=audit;write(output/'conversion_report.json',r)
        self.notify('log',f'生成完成：旧问题{r["old_selected"]}，更新问题{r["update_selected"]}，更新文档{r["update_docs"]}\n{output / "manifest.json"}\n')
        if not r['counts_complete']:self.notify('log','注意：实际问题数未达到目标，请查看conversion_report.json。\n')
        self.notify('complete',str(output/'manifest.json'))

    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='log':self.log.insert('end',value);self.log.see('end')
                elif kind=='session':self.pending_session=value
                elif kind=='review':
                    self.status.set('等待核验：编辑evidence_review.json，保存后点击“核验完成，继续转换”。')
                    self.log.insert('end',f'核验文件：{value}\n原文目录：evidence_catalog.json\n具体填写方式见README。\n')
                    messagebox.showinfo('需要核验证据','候选证据已生成。\n打开本次输出目录，编辑evidence_review.json；核验后保存，再点击继续。')
                elif kind=='error':
                    self.status.set('处理未完成；请查看错误信息。')
                    self.log.insert('end',value+'\n');messagebox.showerror('处理失败',value[-1600:])
                elif kind=='complete':
                    self.status.set('已生成manifest。')
                    messagebox.showinfo('完成','manifest已生成：\n'+value)
                elif kind=='idle':
                    self.busy=False;self.start_button.configure(state='normal')
                    self.continue_button.configure(state='normal' if self.pending_session else 'disabled')
        except queue.Empty:pass
        self.root.after(100,self.poll)

    def open_output(self):
        path=Path(self.pending_session['out']) if self.pending_session else Path(self.output.get())
        if not path.exists():messagebox.showinfo('目录','输出目录尚未生成。');return
        if sys.platform=='win32':os.startfile(str(path))
        else:subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(path)])

    def close(self):
        if self.busy and not messagebox.askyesno('退出','正在处理，退出将中断本次运行。是否退出？'):return
        self.root.destroy()


if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
