# Head Count (ML) Dataset & Scripts

Short collection of scripts, dataset splits, and model weights for a head-counting project.

**Repository layout**
- `annotations.xml`: original annotations (if present)
- `app.py`: small app or demo script
- `check.py`, `test.py`: utility / test scripts
- `convert_cvat_to_yolo.py`: CVAT → YOLO converter
- `data.yaml`, `train.txt`: dataset config / lists
- `images/`, `labels/`: dataset files
- `train/`, `val/`, `test_images/`: prepared splits
- `best (3).pt`: example model weight (may be large)

**Quick start**
1. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate        # on Windows
```

2. Install dependencies (if a `requirements.txt` exists):

```bash
pip install -r requirements.txt
```

3. Run the demo/app or tests:

```bash
python app.py
python test.py
```


