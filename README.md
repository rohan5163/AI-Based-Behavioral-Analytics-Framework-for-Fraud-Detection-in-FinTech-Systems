🚀 Key Features

  Behavioural biometric authentication (keystroke & mouse dynamics)

  Separate fraud models for login and transactions

  CNN encoder for behavioural representation learning

  Mahalanobis distance for anomaly detection
  
  Cohort-based global risk comparison
  
  Adaptive learning for genuine users
  
  Real-time risk scoring (ALLOW / MONITOR / BLOCK)
  
  Employee dashboards for fraud monitoring
  
  Fully explainable fraud decisions
  
  Modular & scalable microservice architecture

🧠 Technologies Used
  Layer	Technology
  Frontend	HTML, CSS, JavaScript
  Backend	Node.js (Express)
  ML Engine	Python (Flask)
  ML Models	CNN, Mahalanobis Distance
  Data Processing	NumPy, Pandas
  Model Storage	Joblib, Keras
  Visualization	Custom Dashboards
🏗 System Architecture
Frontend (Browser)
    ↓
Node.js Server (Routing & Control)
    ↓
Python Fraud API (CNN + Mahalanobis)
    ↓
Risk Decision (ALLOW / BLOCK)
    ↓
Dashboards & Logs
📂 Project Structure
project-root/
│
├── public/
│   ├── login.html
│   ├── user_dashboard.html
│   ├── employee_dashboard.html
│   ├── employee_transaction.html
│   ├── train_transaction.html
│   ├── transaction_success.html
│   ├── styles.css
│   └── js/
│       ├── behaviour_tracker.js
│       ├── transaction_tracker.js
│       └── employee_dashboard.js
│
├── python/
│   ├── api.py
│   ├── retrain_model.py
│   ├── retrain_transaction.py
│   ├── user_biometrics.csv
│   ├── transaction_biometrics.csv
│   ├── user_models/
│   └── transaction_models/
│
├── server.js
├── package.json
└── README.md

🧪 Behavioural Features Used

  Typing speed (WPM)
  
  Key hold duration
  
  Inter-key delay
  
  Mouse movement distance
  
  Session duration
  
  Text length normalization
  
  These features capture neuromotor behaviour, which is extremely difficult to spoof.

👤 New User Setup Guide
1️⃣ Start Services
  # Start Python fraud engine
  cd python
  python api.py

# Start Node.js server
  cd ..
  node server.js
  2️⃣ Collect Login Behaviour Data

Open:

  http://localhost:3000/login.html
  
  Login naturally using the same username
  
  Repeat 15–20 times
  
  Data saved to:

python/user_biometrics.csv
3️⃣ Train Login Fraud Model
cd python
python retrain_model.py

Model saved to:

python/user_models/
4️⃣ Collect Transaction Behaviour Data

  Open:
  
  http://localhost:3000/train_transaction.html
  
  Enter owner name (same username)
  
  Type transactions naturally
  
  Repeat 20–25 times
  
  Data saved to:

python/transaction_biometrics.csv
5️⃣ Train Transaction Fraud Model
  cd python
  python retrain_transaction.py
  
  Model saved to:

python/transaction_models/
6️⃣ Run Fraud Detection
  
  Login fraud detection happens automatically on login
  
  Transaction fraud detection runs during payment attempts
  
  Allowed transactions redirect to:
  
  transaction_success.html
  📊 Fraud Analytics Dashboards
  Employee Login Analytics
  http://localhost:3000/employee_dashboard.html
  Employee Transaction Analytics
  Click “Transaction Overview”

Dashboards show:

  Risk score
  
  Decision
  
  Model used
  
  Behavioural explanation

🛡 Security & Fraud Logic

  User-specific behavioural profiles
  
  Cohort-based global anomaly detection
  
  Hard security gates for bots
  
  Rolling risk smoothing
  
  Adaptive centroid updates
  
  Cold-start safe handling

⚠️ Important Notes

  Login and transaction models are fully isolated
  
  Usernames/owners are case-normalized
  
  Minimum 20 samples recommended for stable models
  
  CSV storage used for simplicity (DB ready for production)

🔮 Future Improvements

  LSTM / Transformer encoders
  
  Device fingerprinting
  
  Continuous authentication
  
  Model drift detection
  
  Database-backed storage
  
  Production deployment with Docker

👨‍💻 Author

ROHAN
Behavioural Biometrics & Fraud Analytics
Computer Science / AI / Security

📜 License

This project is for educational and research purposes.
Not intended for direct production use without further security audits.
