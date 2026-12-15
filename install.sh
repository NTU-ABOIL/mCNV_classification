python3 -m venv .venv_Swin
source .venv_Swin/bin/activate
pip install --upgrade pip 
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install timm numpy pandas pillow scikit-learn tqdm matplotlib