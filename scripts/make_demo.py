"""Build the Edge Dispatch console prototype -> demo/index.html (open it in a browser).
Needs: results from evaluate/eval_one, by_task_type.py, cache_study.py (already in results/)."""
import os, runpy
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
for s in ["build_map.py", "export_console.py", "results_summary.py"]:
    runpy.run_path(os.path.join("scripts", s), run_name="__main__")
tpl = open("demo/console_template.html").read()
page = (tpl.replace("/*MAP*/null", open("results/map_layers.json").read())
           .replace("/*DATA*/null", open("results/console_data.json").read())
           .replace("/*RES*/null", open("results/console_results.json").read()))
open("demo/index.html", "w").write(page)
print("wrote demo/index.html (%d KB) - open it in your browser" % (len(page) // 1024))
