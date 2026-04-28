import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from scipy.stats import pearsonr, spearmanr

df = pd.read_csv("D:/ProgramFilesFolder/Programming/university/ml_ai/лр1/кхм/5_fireballs/5_fireballs/fireballs/cneos_fireball_data.csv")

# 1

def parse_c(c):
    if pd.isna(c) or c == "": return np.nan
    c = str(c)
    val = float(c[:-1])
    if c[-1] in ["S", "W"]: val = -val
    return val

df["Lat"] = df["Latitude (deg.)"].apply(parse_c)
df["Lon"] = df["Longitude (deg.)"].apply(parse_c)
df["Datetime"] = pd.to_datetime(df["Peak Brightness Date/Time (UT)"])

new_df = df.dropna(subset=["Velocity (km/s)"])

print("\nРазмер набора данных до удаления:", df.shape)
print("Размер набора данных после удаления:", new_df.shape)

# 2

max_energy_idx = df["Total Radiated Energy (J)"].idxmax()
best_meteor = df.loc[max_energy_idx]

print(f"\nМетеорит с наибольшим количеством высвободившейся энергии был зафиксирован: {best_meteor['Datetime']}")
print(f"Координаты: Широта {best_meteor['Lat']}, Долгота {best_meteor['Lon']}")
print(f"Энергия: {best_meteor['Total Radiated Energy (J)']} Дж")

# 3

df["Lat_bin"] = (df["Lat"] // 10) * 10
df["Lon_bin"] = (df["Lon"] // 10) * 10

top_region = df.groupby(["Lat_bin", "Lon_bin"]).size().idxmax()
max_count = df.groupby(["Lat_bin", "Lon_bin"]).size().max()

print(f"\nМаксимальная концентрация ({max_count} метеоритов) была зафиксирована в области:")
print(f"Широта: от {top_region[0]} до {top_region[0]+10}")
print(f"Долгота: от {top_region[1]} до {top_region[1]+10}")

plt.figure(figsize=(10, 5))
plt.scatter(df["Lon"], df["Lat"], alpha=0.5, s=10, label="Метеориты")
plt.scatter(
    top_region[1] + 5,
    top_region[0] + 5,
    color="red",
    s=100,
    marker="X",
    label="Зона макс. концентрации",
)
plt.title("Карта падений метеоритов")
plt.xlabel("Долгота")
plt.ylabel("Широта")
plt.legend()
plt.grid(True)
plt.show()

# 4
cols_for_impute = ["Velocity (km/s)", "Altitude (km)", "Total Radiated Energy (J)"]

imputer = KNNImputer(n_neighbors=5)
df[cols_for_impute] = imputer.fit_transform(df[cols_for_impute])

print("\nПропуски в скорости заполнены методом K-ближайших соседей.")

# 5
min_v = df["Velocity (km/s)"].min()
max_v = df["Velocity (km/s)"].max()

print(f"\nМинимальная скорость метеорита: {min_v:.2f} км/с")
print(f"Максимальная скорость метеорита: {max_v:.2f} км/с")

# 6

df["Month"] = df["Datetime"].dt.month

# Функция для сопоставления месяца и времени года
def season(month):
    if month in [12, 1, 2]:
        return "Зима"
    elif month in [3, 4, 5]:
        return "Весна"
    elif month in [6, 7, 8]:
        return "Лето"
    else:
        return "Осень"

df["Season"] = df["Month"].apply(season)
season_counts = df["Season"].value_counts()

print(f"\nВремя года с максимальной вероятностью появления метеоритов: {season_counts.idxmax()}")

# Гистограмма по временам года
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Season", order=["Зима", "Весна", "Лето", "Осень"])
plt.title("Количество метеоритов по временам года")
plt.ylabel("Количество")
plt.show()

# 7
df["Hour"] = df["Datetime"].dt.hour

plt.figure(figsize=(10, 4))
sns.histplot(df["Hour"], bins=24, kde=False, color="purple")
plt.title("Частота появления метеоритов по часам суток (UT)")
plt.xlabel("Часы (0-23)")
plt.ylabel("Частота")
plt.xticks(range(0, 24))
plt.show()

# 8
month_counts = df["Month"].value_counts()
print(
    f"\nМесяц года с максимальной вероятностью появления метеоритов: Месяц №{month_counts.idxmax()}"
)

plt.figure(figsize=(8, 4))
sns.countplot(data=df, x="Month", palette="viridis")
plt.title("Количество метеоритов по месяцам")
plt.xlabel("Месяц")
plt.ylabel("Количество")
plt.show()

# 9
corr_data = df.dropna(subset=["Altitude (km)", "Total Radiated Energy (J)"])

pearson_corr, p_pearson = pearsonr(
    corr_data["Altitude (km)"], corr_data["Total Radiated Energy (J)"]
)
spearman_corr, p_spearman = spearmanr(
    corr_data["Altitude (km)"], corr_data["Total Radiated Energy (J)"]
)

print(f"\nКорреляция Пирсона: {pearson_corr:.3f} (p-value: {p_pearson:.3e})")
print(f"Корреляция Спирмена: {spearman_corr:.3f} (p-value: {p_spearman:.3e})")

# 10
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Гистограмма высоты
sns.histplot(df["Altitude (km)"], bins=20, ax=ax[0], color="skyblue")
ax[0].set_title("Распределение высоты (Altitude)")

# Гистограмма энергии
sns.histplot(
    df["Total Radiated Energy (J)"],
    bins=30,
    ax=ax[1],
    color="salmon",
    log_scale=(True, True),
)
ax[1].set_title("Распределение излученной энергии (log scale X и Y)")

plt.tight_layout()
plt.show()

