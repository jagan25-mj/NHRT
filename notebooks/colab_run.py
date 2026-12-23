"""Run the training cells of several Colab notebooks in one session, after the setup and data cells of any of them:

    %run -i notebooks/colab_run.py 05 04 07

Finished runs are skipped and a half-finished run continues, so the same line works again after a disconnect.
"""
import glob
import json
import sys
import traceback

for number in sys.argv[1:]:
    with open(glob.glob(f"notebooks/colab_planning/{number}_*.ipynb")[0]) as f:
        cells = [c for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    try:
        for c in cells[2:]:  # the first two cells are setup and data
            exec("".join(c["source"]), globals())
    except Exception:  # report it and go on with the next notebook
        traceback.print_exc()
