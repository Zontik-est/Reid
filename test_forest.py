import numpy as np
import pandas as pd

from forest import class_counts, prepare_data


def test_class_counts_are_sorted():
    frame = pd.DataFrame({"Cover_Type": [2, 1, 2, 3]})

    assert class_counts(frame) == {1: 1, 2: 2, 3: 1}


def test_prepare_data_stratifies_and_builds_all_feature_groups(capsys):
    rows = []
    for label in range(1, 8):
        for _ in range(5):
            row = {
                "Cover_Type": label,
                "Elevation": label,
                "Aspect": label,
                "Slope": label,
                "Horizontal_Distance_To_Hydrology": label,
                "Vertical_Distance_To_Hydrology": label,
                "Horizontal_Distance_To_Roadways": label,
                "Hillshade_9am": label,
                "Hillshade_Noon": label,
                "Hillshade_3pm": label,
                "Horizontal_Distance_To_Fire_Points": label,
            }
            row.update({f"Wilderness_Area_{i}": 0 for i in range(4)})
            row.update({f"Soil_Type_{i}": 0 for i in range(40)})
            rows.append(row)

    result = prepare_data(pd.DataFrame(rows))
    X_train, X_test, y_train, y_test = result[:4]

    assert X_train.shape == (28, 54)
    assert X_test.shape == (7, 54)
    assert len(np.unique(y_test)) == 7
    assert "total features: 54" in capsys.readouterr().out
