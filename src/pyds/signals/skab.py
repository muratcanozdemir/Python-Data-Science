"""The Skoltech Anomaly Benchmark: sensor recordings from a water pump rig, each with one induced fault.

I. Katser and V. Kozitsin, https://github.com/waico/SKAB (GPL-3.0)
"""

from pathlib import Path

import pandas as pd

from pyds.core.data import fetch

URL = "https://raw.githubusercontent.com/waico/SKAB/b2c0d46c2971dcbfe71e26087b6d231998bb91c2/data/{}"
FILES = {
    "other/1.csv": "24405bdd205b4375d72c8b619c7504e2",
    "other/2.csv": "ee3f2148a5c0a063269ca5c7c3c98910",
    "other/3.csv": "7799c089a2c2e5b50f867415ed86e98b",
    "other/4.csv": "77b17895e82cb7b4177ffb6149e0be25",
    "other/5.csv": "785408ba13ef863dbd68e1bca6f74c3f",
    "other/6.csv": "44c2b21f8fac650b12706244e912bd6d",
    "other/7.csv": "a95708b9c802b7e7ef964bb22b9ec60a",
    "other/8.csv": "11d1b9cb334abb2a4ddb43bc5d18bfbc",
    "other/9.csv": "6d829df9735442df03b609b8a5ca8466",
    "other/10.csv": "e07fdff2d29586c0fff6fa40ff536b47",
    "other/11.csv": "8d89550d4ab1760afc1b505485ae3310",
    "other/12.csv": "b3f8afcd885454b9eda97d40e14da79c",
    "other/13.csv": "a204ccf62586d735c54cf6009f9a46b9",
    "other/14.csv": "01ca923a24281bccf0cf7c34ed94c5ba",
    "valve1/0.csv": "26f2eb58023a3c778aee6712689da611",
    "valve1/1.csv": "d57d78c9be6d41285f9cb0239281238d",
    "valve1/2.csv": "0c2ed457da83a1db935c6b48fdfdb185",
    "valve1/3.csv": "9289a94e83072365a5fd6a2ba0c675c3",
    "valve1/4.csv": "4e87fac5785dc7ee0deaf58465ccea5d",
    "valve1/5.csv": "502f050076f38b4c9fc2630248b4dc4e",
    "valve1/6.csv": "5bec9f26b5968cef6eebd3d5bd3dcd52",
    "valve1/7.csv": "45a5d977aa41f321411f2f875f2b7469",
    "valve1/8.csv": "a9171a4dd520f2d6ae0511ab6953222a",
    "valve1/9.csv": "b01a9dba9ad2b07e315bc4ace590a5c7",
    "valve1/10.csv": "a42bb9eca4603f27f2bbdef6696df8b3",
    "valve1/11.csv": "2b5e2d64080dc29b8b29ee44f2359c96",
    "valve1/12.csv": "69ee500b5320eea20cc63bb8e08d3cb5",
    "valve1/13.csv": "dab6f4c28fe1bee533b366ab1a5fab5c",
    "valve1/14.csv": "0b6b8323f9f68609e4c7d3a1d3f54bd5",
    "valve1/15.csv": "8794513c422f1d7dbe28a6be1c0b91b9",
    "valve2/0.csv": "81f3466bd2478d7e4fb6dab6004c7e74",
    "valve2/1.csv": "64cd589414077d0983ad7a10fc82587f",
    "valve2/2.csv": "9fae6ac47979853c833c4fd1c17ff445",
    "valve2/3.csv": "37fd967884edb15b42e63366876f2fca",
}


def load_skab(folder):
    """Download what is missing, check it, and return {name: (sensor readings, anomaly labels)}."""
    runs = {}
    for name, md5 in FILES.items():
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pd.read_csv(fetch(URL.format(name), path, md5), sep=";")
        sensors = table.drop(columns=["datetime", "anomaly", "changepoint"])
        runs[name] = sensors.to_numpy(float), table["anomaly"].to_numpy(int)
    return runs
