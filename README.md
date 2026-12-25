# RailPredict AI
Train delay, delay duration and risk prediction with an interactive Streamlit app.

Risk levels (project definition): Low under 15 min, Medium 37-120, High over 120.
The data has no delays of 15-36 minutes, so it may be synthetic.

## Run
1. Copy `indian_railways_preprocessed.csv` into this folder
2. `python -m pip install -r requirements.txt`
3. `python train.py`
4. `python -m streamlit run app.py`
