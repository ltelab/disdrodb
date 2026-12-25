# -----------------------------------------------------------------------------.
# Copyright (c) 2021-2026 DISDRODB developers
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
# -----------------------------------------------------------------------------.
"""DISDRODB reader for the CTU Thies LPM in Prague-Letnany logged by a Campbell CR6.

Raw files are Campbell TOA5 tables (``TOA5_<logger>.Letnany<N>.dat``) written every
minute by the CR6 programs ``disdro_prog_1.CR6`` / ``disdro_prog_2.CR6``.
The last column (``Disdro``) holds the full Thies telegram 4 as received on the
serial port (STX and the terminating CR stripped by the logger).

Particularities handled here:

- The LPM internal clock was never set (it reports dates in 2009-2011), so the
  telegram date/time fields are discarded and the CR6 ``TIMESTAMP`` is used.
  The logger timestamp marks the end of the 1-minute scan. The CR6 clock runs on
  CET (UTC+1) without daylight saving; times are converted to UTC.
- The logged strings contain a few spurious bytes inserted at fixed positions
  (e.g. ``000.00c_0`` instead of ``000.000``). They are removed from the numeric
  telegram fields, and each telegram is accepted only if the cleaned content
  reproduces the instrument's own checksum. Telegrams failing the checksum are
  dropped.
"""

import re

import pandas as pd

from disdrodb.l0.l0_reader import is_documented_by, reader_generic_docstring
from disdrodb.l0.l0a_processing import read_raw_text_file

# Telegram 4 fields preceding the 22x20 spectrum (firmware 2.43)
TELEGRAM_HEADER = [
    "device_address",
    "sensor_serial_number",
    "software_version",
    "sensor_date",
    "sensor_time",
    "weather_code_synop_4677_5min",
    "weather_code_synop_4680_5min",
    "weather_code_metar_4678_5min",
    "precipitation_rate_5min",
    "weather_code_synop_4677",
    "weather_code_synop_4680",
    "weather_code_metar_4678",
    "precipitation_rate",
    "rainfall_rate",
    "snowfall_rate",
    "precipitation_accumulated",
    "mor_visibility",
    "reflectivity",
    "quality_index",
    "max_hail_diameter",
    "laser_status",
    "static_signal_status",
    "laser_temperature_analog_status",
    "laser_temperature_digital_status",
    "laser_current_analog_status",
    "laser_current_digital_status",
    "sensor_voltage_supply_status",
    "current_heating_pane_transmitter_head_status",
    "current_heating_pane_receiver_head_status",
    "temperature_sensor_status",
    "current_heating_voltage_supply_status",
    "current_heating_house_status",
    "current_heating_heads_status",
    "current_heating_carriers_status",
    "control_output_laser_power_status",
    "reserved_status",
    "temperature_interior",
    "laser_temperature",
    "laser_current_average",
    "control_voltage",
    "optical_control_voltage_output",
    "sensor_voltage_supply",
    "current_heating_pane_transmitter_head",
    "current_heating_pane_receiver_head",
    "temperature_ambient",
    "current_heating_voltage_supply",
    "current_heating_house",
    "current_heating_heads",
    "current_heating_carriers",
    "number_particles",
    "number_particles_internal_data",
    "number_particles_min_speed",
    "number_particles_min_speed_internal_data",
    "number_particles_max_speed",
    "number_particles_max_speed_internal_data",
    "number_particles_min_diameter",
    "number_particles_min_diameter_internal_data",
    "number_particles_no_hydrometeor",
    "number_particles_no_hydrometeor_internal_data",
    "number_particles_unknown_classification",
    "total_gross_volume_unknown_classification",
    "number_particles_hail",
    "total_gross_volume_hail",
    "number_particles_solid_precipitation",
    "total_gross_volume_solid_precipitation",
    "number_particles_large_pellet",
    "total_gross_volume_large_pellet",
    "number_particles_small_pellet",
    "total_gross_volume_small_pellet",
    "number_particles_snowgrain",
    "total_gross_volume_snowgrain",
    "number_particles_rain",
    "total_gross_volume_rain",
    "number_particles_small_rain",
    "total_gross_volume_small_rain",
    "number_particles_drizzle",
    "total_gross_volume_drizzle",
    "number_particles_class_9",
    "number_particles_class_9_internal_data",
]
N_HEADER = len(TELEGRAM_HEADER)  # 79
N_BINS = 440  # 22 diameter x 20 velocity classes
N_FIELDS = N_HEADER + N_BINS + 2  # + checksum + empty field after trailing ';'
# Non-numeric telegram fields: sensor date, sensor time and the two METAR codes
TEXT_FIELDS = [3, 4, 7, 11]

# Thies checksum: two's complement of the byte sum (manual 021341/11/21, p. 52).
# For this instrument, (checksum + sum(STX + telegram body)) % 256 == 171 for >99.9 %
# of the telegrams captured directly on the serial line in 2014 and of the
# CR6-logged telegrams once the inserted bytes are removed.
CHECKSUM_CONSTANT = 171
_JUNK = re.compile(r"[^0-9.+\-]")


def _checksum_ok(body, checksum):
    """Return True if the cleaned telegram body reproduces the instrument checksum."""
    try:
        value = int(checksum, 16)
    except (TypeError, ValueError):
        return False
    return (value + sum(("\x02" + body).encode("latin-1"))) % 256 == CHECKSUM_CONSTANT


@is_documented_by(reader_generic_docstring)
def reader(
    filepath,
    logger=None,
):
    """Reader."""
    ##------------------------------------------------------------------------.
    #### Define raw data headers
    column_names = ["TO_BE_SPLITTED"]

    ##------------------------------------------------------------------------.
    #### Define reader options
    reader_kwargs = {}
    # - Read each line as a single string
    reader_kwargs["delimiter"] = "\\n"
    # - Do not interpret TOA5 quotes (the telegram is a quoted string)
    reader_kwargs["quoting"] = 3
    # - Avoid first column to become df index
    reader_kwargs["index_col"] = False
    # - Column names are passed explicitly
    reader_kwargs["header"] = None
    # - Skip the 4 TOA5 header lines
    reader_kwargs["skiprows"] = 4
    # - Define behaviour when encountering bad lines
    reader_kwargs["on_bad_lines"] = "skip"
    # - Python engine is required for the newline delimiter
    reader_kwargs["engine"] = "python"
    # - Define on-the-fly decompression of on-disk data
    reader_kwargs["compression"] = "infer"
    # - Corrupted bytes must not stop the reading
    reader_kwargs["encoding"] = "latin-1"
    reader_kwargs["encoding_errors"] = "replace"
    # - Do not convert anything to NaN at this stage
    reader_kwargs["na_values"] = []
    reader_kwargs["keep_default_na"] = False

    ##------------------------------------------------------------------------.
    #### Read the data
    df = read_raw_text_file(
        filepath=filepath,
        column_names=column_names,
        reader_kwargs=reader_kwargs,
        logger=logger,
    )

    ##------------------------------------------------------------------------.
    #### Adapt the dataframe to adhere to DISDRODB L0 standards
    records = []
    for line in df["TO_BE_SPLITTED"].astype(str):
        # Logger timestamp (first TOA5 column) and telegram (last TOA5 column, no commas inside)
        timestamp = line.split(",", 1)[0].strip('"')
        fields = line.rsplit(",", 1)[-1].strip().strip('"').lstrip("\x02").split(";")
        # Keep only complete telegrams
        if len(fields) != N_FIELDS:
            continue
        # Remove spurious bytes from numeric fields
        for i in range(N_FIELDS - 2):
            if i not in TEXT_FIELDS and _JUNK.search(fields[i]):
                fields[i] = _JUNK.sub("", fields[i])
        # Validate the telegram against its checksum
        if not _checksum_ok(";".join(fields[: N_FIELDS - 2]) + ";", fields[N_FIELDS - 2]):
            continue
        records.append([timestamp, *fields[:N_HEADER], ";".join(fields[N_HEADER : N_HEADER + N_BINS])])

    if len(records) == 0:
        raise ValueError(f"No complete LPM telegram with a valid checksum in {filepath}.")

    # Assemble the L0A dataframe
    df = pd.DataFrame(records, columns=["time", *TELEGRAM_HEADER, "raw_drop_number"])
    # The CR6 clock runs on CET (UTC+1) all year (no daylight saving): convert to UTC
    df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%d %H:%M:%S", errors="coerce") - pd.Timedelta(hours=1)

    # Drop rows with invalid time
    df = df[~df["time"].isna()]

    # Drop columns not agreeing with DISDRODB L0 standards
    # - sensor_date / sensor_time: internal LPM clock was never set
    columns_to_drop = [
        "device_address",
        "sensor_serial_number",
        "software_version",
        "sensor_date",
        "sensor_time",
    ]
    df = df.drop(columns=columns_to_drop)
    return df.reset_index(drop=True)
