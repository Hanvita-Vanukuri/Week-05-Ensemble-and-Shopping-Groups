"""One-command execution; preserve actual stdout/stderr and stop on failures."""
import os
import subprocess
import sys
import platform
import numpy
import sklearn
import matplotlib
from common import ROOT, OUTPUT, write_text


def main():
    versions=f'Python {platform.python_version()}\nInterpreter: {sys.executable}\nNumPy {numpy.__version__}\nscikit-learn {sklearn.__version__}\nMatplotlib {matplotlib.__version__}'
    print(versions); write_text(OUTPUT/'environment.txt',versions)
    scripts=[('walkthrough/lesson.py','lesson'),('walkthrough/ensemble_comparison.py','ensemble_comparison'),
             ('walkthrough/cluster_comparison.py','cluster_comparison'),('classification.py','classification'),
             ('shopping_groups.py','shopping_groups'),('guided_practice.py','guided_practice')]
    env=os.environ.copy()
    env.update({'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    for path,output in scripts:
        print(f'\n--- {path} ---',flush=True)
        result=subprocess.run([sys.executable,str(ROOT/path)],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(result.stdout, end=''); (OUTPUT/f'{output}.txt').write_text(result.stdout,encoding='utf-8')
        if result.returncode: raise SystemExit(f'{path} failed with exit code {result.returncode}; inspect outputs/{output}.txt')
    print('\nAll experiments finished successfully. See outputs/, plots/, reports/, and data/.')


if __name__=='__main__':
    main()
