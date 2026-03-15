import numpy as np
from sklearn.linear_model import LinearRegression

def get_rms(file_path):

    amplitudes = []

    with open(file_path, "r") as f:
        for line in f:
            parts = line.split()

            if len(parts) >= 2:
                try:
                    amp = float(parts[1])
                    amplitudes.append(amp)
                except:
                    pass

    amplitudes = np.array(amplitudes)

    rms = np.sqrt(np.mean(amplitudes**2))

    return rms


files = [
"A_CH-06 A_NAA_1490__Jun24.txt",
"A_CH-06 A_NAA_1490__Oct24.txt",
"A_CH-06 A_NAA_1490__Sep24.txt",
"A_Cooling Pump OAH 02_M1H_1480_Jun24.txt",
"A_Cooling Pump OAH 02_M1H_1480_Oct24.txt",
"A_Cooling Pump OAH 02_M1H_1480_Sep24.txt",
"A_Jockey pump_M1A_2925__Jun24.txt",
"A_Jockey pump_M1A_2925__Oct24.txt",
"A_Jockey pump_M1A_2925__Sep24.txt",
]

rms_values = []

for f in files:
    rms = get_rms(f)
    rms_values.append(rms)

print("RMS =", rms_values)


vibration = np.array(rms_values).reshape(-1,1)

time = np.arange(len(vibration)).reshape(-1,1)

model = LinearRegression()
model.fit(time, vibration)

future = np.array([[5],[6],[7]])

pred = model.predict(future)

def get_label(rms):

    if rms < 0.3:
        return "Normal"
    
    elif rms <= 0.5:
        return "Warning"
    
    else:
        return "Danger"


print("\nMachine Status")

for i, rms in enumerate(rms_values):
    label = get_label(rms)
    print(f"Machine {i+1} RMS = {rms:.4f} -> {label}")


print("\nPrediction")

for i, value in enumerate(pred):
    rms = value[0]
    label = get_label(rms)
    print(f"Future {i+1} RMS = {rms:.4f} -> {label}")