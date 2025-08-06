# Duet Algorithm – Medical Carpool Optimization

This project implements a custom scheduling algorithm to optimize non-emergency medical transportation (NEMT) services. The algorithm assigns patients to shared rides based on pickup location, time flexibility, appointment constraints, and vehicle capacity — improving efficiency, reducing costs, and minimizing the number of trips needed.

---

## 🚀 Features

- 🧠 **K-means++ clustering** to group nearby patients geographically (helps with region-based assignments)
- ⏰ **Time-based chaining** to match patients within 30-minute pickup windows (pickup window times can be adjusted)
- 📍 **Google Maps Distance Matrix API** integration for travel time validation (measure on-time performance)
- 🚗 **Vehicle capacity enforcement** to prevent overbooking (No clown cars here!)
- 📊 **Flexible vs. fixed pickup time** logic with appointment feasibility checks (Accounts for patients with no set appointment times)
- 📄 **Excel output** showing final groupings, estimated pickup/dropoff times, and trips saved 

---

## 📁 Project Structure

Duet/
├── duet_algo.py         # Main algorithm script
├── requirements.txt     # Python dependencies
├── .env                 # API key (not tracked by Git)
├── .gitignore           # Files to ignore in Git
└── README.md            # You’re here!

---

## ⚙️ How to Run

### 1. Clone the Repo

```bash
git clone https://github.com/KevinTheWhale/duet_algo.git
cd duet_algo
```

### 2. Set Up a virtual env.
```
python3 -m venv 
source "name-of-your-virtual-env"/bin/activate
```

### 3. Install Dependencies
```
pip install -r requirements.txt
```

### 4. Set Up Your API Key
Create .env file in project root folder then add the following then save:
GOOGLE_MAPS_API_KEY=your-api-key-here

### 5. Run the Script
bash
```
python duet_algo.py
```



🧪 Sample Output (Excel .xlsx)
	•	Client name
	•	Cluster assignment
	•	Estimated pickup/dropoff time
	•	Trip groupings
	•	Number of trips saved

 📦 Dependencies
	•	pandas
	•	scikit-learn
	•	googlemaps
	•	openpyxl (for Excel output)
	•	python-dotenv (for loading API key)

Install with:
pip install -r requirements.txt
