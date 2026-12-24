"""Banknote Authentication: Streamlit app. Run with:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from common import FEATURES, FEATURE_HELP, input_bounds, load_artifacts, predict, validate_inputs

st.set_page_config(page_title="Banknote Authentication", page_icon="💵", layout="centered")


@st.cache_resource
def get_artifacts():
    return load_artifacts()  # loaded once; the model is never retrained here


try:
    model, scaler, meta = get_artifacts()
except FileNotFoundError:
    st.error("Model files not found in the `model/` folder. Run `python train.py` first.")
    st.stop()

KEYS = {f: f"in_{f}" for f in FEATURES}


def load_sample(label: str):
    sample = next(s for s in meta["samples"] if s["true_label"] == label)
    for f in FEATURES:
        st.session_state[KEYS[f]] = round(sample["features"][f], 4)
    st.session_state.pop("result", None)


def clear_inputs():
    for f in FEATURES:
        st.session_state[KEYS[f]] = None
    st.session_state.pop("result", None)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write("A Multi-Layer Perceptron (MLP) neural network trained on the UCI Banknote "
             "Authentication dataset (1,372 raw notes, 1,348 unique after removing 24 duplicates, 4 image features).")
    st.caption("This app uses numerical features extracted from banknote images. "
               "It does not scan images.")
    st.subheader("Model")
    st.write(f"Configuration: **{meta['final_config']}**")
    st.write(f"Hidden layers: `{tuple(meta['final_params']['hidden_layer_sizes'])}`")
    st.write(f"Activation: `{meta['final_params']['activation']}`")
    tm = meta["test_metrics"]
    st.write(f"Test accuracy: **{tm['test_acc']:.2%}**")
    st.write(f"Test F1-score: **{tm['f1']:.2%}**")

# ---------- Main ----------
st.title("💵 Banknote Authentication")
st.write("Enter the four features extracted from a banknote image to predict whether it is "
         "**Authentic** or **Inauthentic**.")

st.subheader("1. Enter feature values")
cols = st.columns(2)
for i, feat in enumerate(FEATURES):
    lo, hi, hard_lo, hard_hi = input_bounds(meta, feat)
    with cols[i % 2]:
        st.number_input(
            feat.capitalize(),
            min_value=float(hard_lo), max_value=float(hard_hi),
            value=None, step=0.1, format="%.4f", key=KEYS[feat],
            placeholder=f"typical range {lo:.1f} to {hi:.1f}",
            help=f"{FEATURE_HELP[feat]}. Training range: {lo:.2f} to {hi:.2f}.",
        )

b1, b2, b3, b4 = st.columns(4)
predict_clicked = b1.button("Predict", type="primary", use_container_width=True)
b2.button("Sample: Authentic", on_click=load_sample, args=("Authentic",), use_container_width=True)
b3.button("Sample: Inauthentic", on_click=load_sample, args=("Inauthentic",), use_container_width=True)
b4.button("Clear", on_click=clear_inputs, use_container_width=True)

if predict_clicked:
    raw = {f: st.session_state.get(KEYS[f]) for f in FEATURES}
    errors, warns, clean = validate_inputs(raw, meta)
    if errors:
        st.session_state.pop("result", None)
        for e in errors:
            st.error(e)
    else:
        label, probs, scaled = predict(model, scaler, meta, clean)
        st.session_state["result"] = (label, probs, clean, scaled, warns)

if "result" in st.session_state:
    label, probs, clean, scaled, warns = st.session_state["result"]
    st.subheader("2. Prediction")
    for w in warns:
        st.warning(w)
    conf = probs[label]
    if label == "Authentic":
        st.success(f"Predicted class: **{label}**  (confidence {conf:.2%})")
    else:
        st.error(f"Predicted class: **{label}**  (confidence {conf:.2%})")

    pcols = st.columns(len(probs))
    for c, (name, p) in zip(pcols, probs.items()):
        c.metric(f"P({name})", f"{p:.2%}")
    st.bar_chart(pd.DataFrame({"Probability": probs}))

    with st.expander("Input and scaled values"):
        st.dataframe(pd.DataFrame({"input": clean, "scaled (z-score)": dict(zip(FEATURES, scaled))}))
