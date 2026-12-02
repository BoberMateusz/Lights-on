import json
import config


def build_frame_json(frame_id: int, pipeline_vehicles: list) -> str:
    """
    Formatuje wynik klatki do JSON-a z kluczami 'box_2d' oraz 'vehicles'.
    """
    confirmed_vehicles = [v for v in pipeline_vehicles if v.state == "CONFIRMED"]
    emergency_active = len(confirmed_vehicles) > 0

    vehicles_output = []

    # Jeśli emergency_active == True LUB wyłączono filtrowanie w configu
    if emergency_active or not config.ONLY_OUTPUT_IF_EMERGENCY:
        target_list = confirmed_vehicles if config.ONLY_OUTPUT_IF_EMERGENCY else pipeline_vehicles

        for v in target_list:
            vehicles_output.append({
                "confidence": round(float(v.confidence), 4),
                "box_2d": [int(x) for x in v.box],  # [x_min, y_min, x_max, y_max]
                "lightbar_box_2d": [int(x) for x in v.yellow_box] if v.yellow_box else None,
            })

    output_data = {
        "emergency_active": emergency_active,
        "vehicles": vehicles_output
    }

    return json.dumps(output_data, indent=2)