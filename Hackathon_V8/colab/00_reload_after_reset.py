# Hackathon V8 job1c: after a runtime reset, run the start cell, then this cell:
# reloads the tuning tools and the v7 script from GitHub (Chronostone555/Critical) and loads v7 into the app
import urllib.request, hashlib
RAW = 'https://raw.githubusercontent.com/Chronostone555/Critical/main/hackathon_v7/'
get = lambda p: urllib.request.urlopen(RAW + p).read().decode('utf-8')
SCRIPT_V7 = get('final/script.py'); PROMPTS_V7 = get('final/prompts.txt')
assert hashlib.md5(SCRIPT_V7.encode()).hexdigest() == '50756208237595f673854f6f042b5b07'
app.prompt_area.value = PROMPTS_V7; app.script_area.value = SCRIPT_V7
exec(get('colab/01_tools_8views_gpu.py'))
nsF = fast_ns(SCRIPT_V7)
app._press()
report(f'job1c READY app {app.train.score:.4f} nsF ok')
