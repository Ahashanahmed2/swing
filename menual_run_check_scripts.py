# menual_run_check_scripts.py
#git remote add origin https://github.com/Ahashanahmed2/swing.git



#train.py
import sys
import subprocess
import os

scripts = [
    "scripts/hf_download.py",
    #"scripts/rsi.py",
    #"scripts/export_unknown_symbols.py",
    #"scripts/cleanup_ppo_all.py",
    #"scripts/generate_pdf.py",
    #"scripts/dayliMassage.py",
    "scripts/train_signal.py"
]

for script in scripts:
    script_path=os.path.abspath(script)
    try:
        subprocess.run([sys.executable,script_path],check=True)
        print(f"Finished {script}")
    except subprocess.CalledProcessError as e:
        print(f"Error running {script}:{e}")
        break
    except FileNotFoundError:
        print(f"File not found :{script}")
        break
