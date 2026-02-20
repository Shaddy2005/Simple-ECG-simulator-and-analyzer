import numpy as np 
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

#Time axis
fs = 500  # Sampling frequency
t = np.linspace(0, 5, 5 * fs)  # 5 seconds duration
# Simulated ECG signal (using a simple sine wave for demonstration)
ecg = 0.6 * np.sin(2 * np.pi * 1.5 * t) #base rythm at 1.5 Hz (90 bpm)
ecg += 0.2 * np.sin(2 * np.pi * 50 * t) #high frequency component

# Plot the simulated ECG signal
plt.plot(t, ecg)
plt.title('Simulated ECG Signal')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.show()

# Add noise to the ECG signal
noise = 0.3 * np.random.randn(len(t))  # Additive white Gaussian noise
noisy_ecg = ecg + noise

# Plot the noisy ECG signal
plt.plot(t, noisy_ecg)
plt.title('Noisy Simulated ECG Signal')
plt.show()

from scipy.signal import find_peaks
# Detect R-peaks in the noisy ECG signal
peaks, _ = find_peaks(noisy_ecg, distance=fs/2)  # Minimum distance between peaks (0.5 seconds)
plt.plot(t, noisy_ecg)
plt.plot(t[peaks], noisy_ecg[peaks], 'ro')  # Mark detected peaks
plt.title('Detected R-peaks in Noisy ECG Signal')
plt.show()

rr_intervals = np.diff(t[peaks])  # Calculate RR intervals
avg_rr = np.mean(rr_intervals)  # Average RR interval
heart_rate = 60 / avg_rr  # Calculate heart rate in beats per minute

print(f'Average RR Interval: {avg_rr:.2f} seconds')
print(f'Estimated Heart Rate: {heart_rate:.2f} bpm')

#--- Butterworth low-pass filter to remove high-frequency noise
def butter_lowpass(lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_lowpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

# Apply bandpass filter to the noisy ECG signal
filtered_ecg = bandpass_filter(noisy_ecg, 0.5, 40, fs)

# plot comparison of noisy and filtered ECG signals
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(t, noisy_ecg, label='Noisy ECG')
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(t, filtered_ecg, label='Filtered ECG', color='red')
plt.legend()
plt.show()