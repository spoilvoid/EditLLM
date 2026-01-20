conda create -n vina python=3.10
conda activate vina

pip install numpy
pip install rdkit

git clone git@github.com:forlilab/molscrub.git
cd molscrub
pip install -e .

pip install gemmi
pip install meeko
pip install prody

conda install -c conda-forge cctbx-base
conda install -c conda-forge vina

pip install py3Dmol
pip install ipywidgets
pip install dimorphite_dl