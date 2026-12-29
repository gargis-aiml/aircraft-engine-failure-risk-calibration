# aircraft-engine-failure-risk-calibration
This project focuses on developing a predictive maintenance framework  for aircraft engine degradation and failure-risk estimation.
## Interactive API Demonstration

It includes a REST API built using **FastAPI** to demonstrate engine failure-risk prediction using the trained and probability-calibrated XGBoost model.

### Launch the API locally

1. Clone the repository and navigate to the project root.
2. Activate your Python virtual environment.
3. Install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the FastAPI application:

   ```bash
   uvicorn api.main:app --reload
   ```

5. Open the interactive API documentation in your browser:

   **http://127.0.0.1:8000/docs**

### Test the prediction endpoint

Within the Swagger UI:

1. Expand the `POST /predict` endpoint.
2. Click **Try it out**.
3. Provide engine-cycle records containing the engine ID, cycle number, three operational settings, and 21 sensor measurements.
4. Set the classification threshold (default: `0.5`).
5. Click **Execute**.

The API processes the engine's historical observations, generates engineered features, and returns the predicted failure probability for its latest observed cycle.

### What the API returns

- Engine identifier
- Latest observed cycle
- Raw model probability
- Calibrated failure-risk probability
- Threshold used for classification
- Threshold-based risk category
- Prediction horizon

### Important usage note

The interactive documentation URL above is a local development endpoint. It becomes accessible only after the API has been started on the user's machine. It is not a publicly hosted API.

The underlying model was developed and evaluated using NASA's C-MAPSS simulated turbofan engine degradation benchmark. Predictions are intended for research and demonstration, not direct operational maintenance decisions.

The pipeline details for business users is stored in docs/Aircraft Engine Failure Risk - Business Pipeline Guide.docx

It gives a non-technical reviewer a way to understand the business purpose of thsi repository and the complete journey without having to read my Python code.