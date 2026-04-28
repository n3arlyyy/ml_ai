import pandas as pd
import numpy as np
from datetime import datetime

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)


data = {
    'название': ['перезагрузить Wi-Fi точку', 'сделать схему 6 корпуса',
                        'провести инвентаризацию', 'настроить сервер',
                        'проверить монитор', 'составить матрицу компетенций',
                        'перезагрузить Wi-Fi точку', 'составить образ для учебных аудиторий',
                        'составить образ для мм аудиторий', 'составить инструкцию'],
    'инициатор' : ['Артем Китов', 'Екатерина Нечаева', 'Павел Пьянов', 'Алексей Смирнов', 'Андрей Семиков',
                   'Константин Турсунов', 'Артем Китов', 'Екатерина Нечаева', 'Екатерина Нечаева', 'Иван Опаров'],
    'назначен' : ['Ярослав Пронякин', 'Иван Опаров', 'Артем Китов', 'Константин Юров', 'Михаил Захаров',
                  'Екатерина Нечаева', 'Ярослав Пронякин', 'Иван Смирнов', 'Никита Климов', 'Алексей Смирнов'],
    'аудитория' : [6216, np.nan, 6520, 6338, 6253, np.nan, 6216, np.nan, np.nan, np.nan],
    'дата' : ['2026-04-06', '2026-02-25', '2026-01-20', '2026-04-01', '2026-03-08',
              '2026-01-13', '2026-04-06', '2025-12-10', '2025-12-20', '2026-03-03'],
}

df = pd.DataFrame(data)

print('\nИсходный DataFrame:')
print(df)


print('\nМетод head:')
print(df.head(3))
print('\nМетод tail:')
print(df.tail(3))
print('\nМетод info():')
df.info()
print('\nМетод describe():')
print(df.describe())
print(f'\nРазмер таблицы: {df.shape}')


missing_counts = df.isnull().sum().sort_values(ascending=False)
missing_percent = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)

print('\nКоличество пустых значений:')
print(missing_counts)
print('\nПроцент пустых значений:')
print(missing_percent)

df = df.fillna(6000)

print('\nИзбавление от пропущенных значений:')
print(df.head(10))


rows_before = len(df)
duplicates_found = df.duplicated().sum()

df = df.drop_duplicates().reset_index(drop=True)
rows_after = len(df)

print(f'\nНайдено дубликатов: {duplicates_found}')
print(f'\nСтрок до удаления: {rows_before}')
print(f'\nСтрок после удаления: {rows_after}')


print('\nВыборка через loc[]:')
print(df.loc[0:3, ['название', 'инициатор', 'назначен']])

print('\nВыборка через iloc[]:')
print(df.iloc[0:4, 0:3])

print('\nФильтрация через query():')
print(df.query('инициатор == "Артем Китов" and назначен == "Ярослав Пронякин"'))


df['дата'] = pd.to_datetime(df['дата'])

today = pd.to_datetime(datetime.now().date())
df['дней_прошло'] = (today - df['дата']).dt.days

df['год'] = df['дата'].dt.year
df['месяц'] = df['дата'].dt.month
df['день'] = df['дата'].dt.day

print('\nОбработанные даты:')
print(df)