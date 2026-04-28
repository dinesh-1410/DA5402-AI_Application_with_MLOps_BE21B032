# User Manual

## Overview

This application accepts a **description** of a support ticket and automatically classifies it into a predefined **ticket type** using a trained machine learning model. Optionally, a **product** field may be submitted for traceability purposes; this value is recorded but does **not** influence the classification outcome.

Supported classification labels (**must match exactly**):

- ACCOUNT
- ORDER
- REFUND
- CONTACT
- PAYMENT
- FEEDBACK
- SHIPPING
- INVOICE
- DELIVERY
- SUBSCRIPTION
- CANCEL

---

## Classification Procedure

1. Navigate to the **Classify** tab within the application.
2. Enter the **Product** (optional), such as the product name or SKU identifier.
3. Provide the **Description** (required) in plain text, detailing the support issue.
4. (Optional) Use the **Sample values** section within the tab for reference format or copy-paste.
5. Click the **Predict ticket type** button to submit the request.
6. The system will return the predicted ticket type, the associated confidence score, and a **Request ID** (this identifier is required for subsequent feedback operations).

*Note: If the description is omitted, the application will not initiate an API call. Connection failures and API-related errors are communicated explicitly to the user.*

---

## Feedback Submission

Submit feedback when the correct ticket type is known and differs from the prediction.

1. Navigate to the **Feedback** tab.
2. Insert the **Request ID** obtained from the Classification step.
3. Specify the **Correct ticket type**, ensuring it matches one of the labels listed above.
4. Click **Submit feedback** to record the correction.

When available, the corresponding description from the original classification is transmitted with the feedback for encrypted storage and subsequent monitoring. The Operations subsystem leverages this information for error rate and drift tracking.

---

## MLOps Stack Overview

The **MLOps Stack Overview** tab provides a summary of the deployed MLOps architecture, including an architectural diagram. For further details on the individual components (DVC, MLflow, Airflow, Prometheus, Grafana), consult this tab or refer to your organization’s platform documentation/runbooks.
