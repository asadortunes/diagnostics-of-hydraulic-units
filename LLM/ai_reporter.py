import json
from datetime import datetime

import ollama

# для каждого датчика: название, причины на стороне агрегата, причины на стороне датчика
SENSORS = {
    "Oil_Pressure_Bar": (
        "давление масла",
        "утечка масла, износ маслонасоса, засорение фильтра или маслопровода, неисправность перепускного клапана",
        "засорение штуцера, повреждение мембраны, обрыв кабеля или потеря сигнала 4–20 мА"),
    "Bearing_Temp_C": (
        "температура подшипника",
        "недостаток или загрязнение смазки, отказ охлаждения, износ подшипника",
        "неисправность термопреобразователя Pt100/Pt1000, плохой тепловой контакт, повреждение кабеля"),
    "Vibration_mm_s": (
        "виброскорость",
        "дисбаланс ротора, расцентровка валов, кавитация, износ подшипника",
        "ослабление крепления датчика, повреждение кабеля, электромагнитные помехи"),
    "RPM": (
        "частота вращения",
        "сброс или наброс нагрузки, сбой регулятора частоты вращения, пуск или останов",
        "загрязнение зубчатого диска, нарушение зазора, обрыв кабеля"),
    "Active_Power_MW": (
        "активная мощность",
        "команда диспетчера, изменение напора, неисправность направляющего аппарата",
        "неисправность измерительных трансформаторов тока или напряжения, дрейф калибровки, помехи"),
    "Water_Flow_m3_h": (
        "расход воды",
        "изменение открытия направляющего аппарата или напора, засорение сороудерживающей решётки",
        "загрязнение расходомера, неверная калибровка, обрыв кабеля"),
}


def get_time(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def ask_model(name: str, character: str, causes: str) -> str:
    response = ollama.chat(
        model="mistral:7b",
        messages=[
            {"role": "system", "content": "Ты инженер по диагностике гидроагрегатов ГЭС. Отвечай только на русском языке."},
            {
                "role": "user",
                "content": (
                    f"Обнаружена аномалия параметра «{name}». Предположительный характер: {character}.\n"
                    f"Возможные причины: {causes}.\n\n"
                    "Выбери не более трёх самых вероятных причин только из этого списка. "
                    "Для каждой напиши конкретное действие: что осмотреть, измерить или прочистить. "
                    "Значения датчика неизвестны, поэтому не пиши, что параметр вырос или упал.\n"
                    "Ответь только двумя строками, без заголовков и вступления:\n"
                    "Возможные причины: ...\n"
                    "Что проверить: ..."
                ),
            },
        ],
        options={"temperature": 0.2},
    )
    return response["message"]["content"].strip()


def get_answer(json_path: str) -> str:
    with open(json_path, "r", encoding="utf-8") as f:
        anomalies = json.load(f)["anomalies"]

    report = ["Отчёт об аномалиях датчиков ГЭС"]
    sensor_number = 0

    for sensor, (name, unit_causes, sensor_causes) in SENSORS.items():
        sensor_anomalies = [a for a in anomalies if a["sensor"] == sensor]
        if not sensor_anomalies:
            continue

        sensor_number += 1
        report.append(f"\n{sensor_number}. Датчик {sensor} ({name})")

        for i, a in enumerate(sensor_anomalies, start=1):
            start = get_time(a["start_time"])
            end = get_time(a["end_time"])
            duration = int((end - start).total_seconds() // 60) + 1

            # одна минута похожа на сбой измерения, более долгое отклонение на проблему агрегата
            if duration == 1:
                character = "ошибка измерения или сбой датчика"
                causes = sensor_causes
                period = start.strftime("%d.%m.%Y, %H:%M")
            else:
                character = "неисправность гидроагрегата или изменение режима"
                causes = unit_causes
                period = f"{start:%d.%m.%Y, %H:%M} – {end:%d.%m.%Y, %H:%M}"

            report.append(f"\nАномалия {i}: {period}, {duration} мин.")
            report.append(f"Характер (предположительно): {character}.")
            report.append(ask_model(name, character, causes))

    return "\n".join(report)