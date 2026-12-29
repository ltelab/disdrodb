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
"""Utility function for DISDRODB product archiving."""

import datetime

import numpy as np
import pandas as pd

from disdrodb.api.info import get_start_end_time_from_filepaths
from disdrodb.api.io import open_netcdf_files
from disdrodb.utils.event import group_timesteps_into_event
from disdrodb.utils.time import ensure_sorted_by_time, temporal_resolution_to_seconds

####---------------------------------------------------------------------------------
#### Time blocks


def check_freq(freq: str) -> None:
    """Check validity of freq argument."""
    valid_freq = ["none", "year", "season", "quarter", "month", "day", "hour"]
    if not isinstance(freq, str):
        raise TypeError("'freq' must be a string.")
    if freq not in valid_freq:
        raise ValueError(
            f"'freq' '{freq}' is not possible. Must be one of: {valid_freq}.",
        )
    return freq


def generate_time_blocks(
    start_time: np.datetime64,
    end_time: np.datetime64,
    freq: str,
    include_end_time: bool = True,
    time_is_interval_end: bool = True,
) -> np.ndarray:
    """Generate time blocks between `start_time` and `end_time` for a given frequency.

    Parameters
    ----------
    start_time : numpy.datetime64
        Inclusive start of the overall time range.
    end_time : numpy.datetime64
        End of the overall time range. Inclusive by default (see include_end_time argument).
    freq : str
        Frequency specifier. Accepted values are:

        - 'none'    : return a single block [start_time, end_time]
        - 'day'     : split into daily blocks
        - 'month'   : split into calendar months
        - 'quarter' : split into calendar quarters
        - 'year'    : split into calendar years
        - 'season'  : split into meteorological seasons (MAM, JJA, SON, DJF)

    include_end_time: bool
        The default is True.
        If False, if the last block end_time is equal to input end_time, such block is removed.
    time_is_interval_end : bool
        Whether time corresponds to the end of measurement/accumulation intervals.
        If True (default), day blocks are [00:00:01, next-day 00:00:00].
        If False, day blocks are [00:00:00, 23:59:59].

    Returns
    -------
    numpy.ndarray
        Array of shape (n, 2) with dtype datetime64[s], where each row is [block_start, block_end].

    """
    freq = check_freq(freq)
    if freq == "none":
        return np.array([[start_time, end_time]], dtype="datetime64[s]")

    # Mapping from our custom freq to pandas frequency codes
    freq_map = {
        "hour": "h",
        "day": "D",
        "month": "M",
        "quarter": "Q",
        "year": "Y",
        "season": "Q-FEB",  # seasons DJF, MAM, JJA, SON
    }

    # When time is interval end, shift input times back by 1s so that
    # pd.period_range assigns them to the correct period.
    # (e.g. 00:00:00 as interval end belongs to the previous day)
    one_second = np.timedelta64(1, "s")
    if time_is_interval_end:
        period_start = start_time - one_second
        period_end = end_time - one_second
    else:
        period_start = start_time
        period_end = end_time

    # Define periods
    periods = pd.period_range(start=period_start, end=period_end, freq=freq_map[freq])

    # Create time blocks
    blocks = []
    for period in periods:
        start = period.start_time.to_datetime64().astype("datetime64[s]")
        if freq == "quarter":
            end = period.end_time.floor("s").to_datetime64().astype("datetime64[s]")
        else:
            end = period.end_time.to_datetime64().astype("datetime64[s]")
        blocks.append([start, end])
    blocks = np.array(blocks, dtype="datetime64[s]")

    # When time is interval end, shift blocks forward by 1s:
    # [00:00:00, 23:59:59] --> [00:00:01, next-day 00:00:00]
    if time_is_interval_end:
        blocks = blocks + one_second

    if not include_end_time and len(blocks) > 0:
        if time_is_interval_end:
            # Check if last block end equals input end_time
            if blocks[-1, 1] == end_time:
                blocks = blocks[:-1]
        # Check if last block start equals input end_time
        elif blocks[-1, 0] == end_time:
            blocks = blocks[:-1]
    return blocks


####----------------------------------------------------------------------------
#### Event/Time partitioning
def identify_events(
    filepaths,
    parallel=False,
    variable="N",
    detection_threshold=5,
    neighbor_min_size=2,
    neighbor_time_interval="5MIN",
    event_max_time_gap="6H",
    event_min_duration="5MIN",
    event_min_size=3,
):
    """Return a list of precipitating events.

    Precipitating events are defined when 'variable' > detection_threshold.
    Any isolated timesteps with precipitation (based on neighborhood criteria) is removed.
    Then, consecutive rainy timesteps are grouped into the same event if the time gap between them does not
    exceed `event_max_time_gap`. Finally, events that do not meet minimum size or duration
    requirements are filtered out.

    Parameters
    ----------
    filepaths: list
        List of L1C file paths.
    variable : str
        Name of the variable to use to apply the event detection.
        The default is "N".
    detection_threshold : int
        Minimum value of 'variable' to consider an event timestep.
    parallel: bool
        Whether to load the files in parallel.
        Set parallel=True only in a multiprocessing environment.
        The default is False.
    neighbor_time_interval : str
        The time interval around a given a timestep defining the neighborhood.
        Only timesteps that fall within this time interval before or after a timestep are considered neighbors.
        The neighbor_time_interval must be at least equal to the dataset sampling interval (temporal resolution) !
        That is for 1-minute data, ``neighbor_time_interval`` should be at least ``1MIN``,
        for 5-minute data it should be at least ``5MIN``, etc.
    neighbor_min_size : int, optional
        The minimum number of neighboring timesteps required within `neighbor_time_interval` for a
        timestep to be considered non-isolated.  Isolated timesteps are removed !

        - If ``neighbor_min_size=0``, then no timestep is considered isolated and no filtering occurs.
        - If ``neighbor_min_size=1``, the timestep must have at least one neighbor within `neighbor_time_interval`.
        - If ``neighbor_min_size=2``, the timestep must have at least two timesteps within `neighbor_time_interval`.

        Defaults to 1.
    event_max_time_gap: str
        The maximum time interval between two timesteps to be considered part of the same event.
        This parameters is used to group timesteps into events !
    event_min_duration : str
        The minimum duration an event must span. Events shorter than this duration are discarded.
    event_min_size : int, optional
        The minimum number of valid timesteps required for an event. Defaults to 1.

    Returns
    -------
    list of dict
        A list of events, where each event is represented as a dictionary with keys:

        - "start_time": np.datetime64, start time of the event
        - "end_time": np.datetime64, end time of the event
        - "duration": np.timedelta64, duration of the event
        - "n_timesteps": int, number of valid timesteps in the event

    """
    # Open datasets in parallel
    ds = open_netcdf_files(filepaths, variables=["time", variable], parallel=parallel, compute=True)
    # Sort dataset by time
    ds = ensure_sorted_by_time(ds)
    # Retrieve variable
    da_variable = ds[variable]
    # Ensure no dimensions other than time
    da_variable = da_variable.isel(velocity_method=0, source=0, missing_dims="ignore")
    if "time" not in da_variable.dims:
        raise ValueError(f"The event definition 'variable' {variable} must have the 'time' dimension.")
    if list(da_variable.dims) != ["time"]:
        raise ValueError(f"The event definition 'variable' {variable} does not have just the 'time' dimension.")

    # Define candidate timesteps to group into events
    idx_valid = da_variable.to_numpy() > detection_threshold
    timesteps = ds["time"].to_numpy()[idx_valid]
    if "sample_interval" in ds:
        sample_interval = ds["sample_interval"].compute().item()
        if temporal_resolution_to_seconds(neighbor_time_interval) < sample_interval:
            msg = f"'neighbor_time_interval' must be at least equal to the dataset temporal resolution ({sample_interval} s)"  # noqa: E501
            raise ValueError(msg)

    # Define event list
    event_list = group_timesteps_into_event(
        timesteps=timesteps,
        neighbor_min_size=neighbor_min_size,
        neighbor_time_interval=neighbor_time_interval,
        event_max_time_gap=event_max_time_gap,
        event_min_duration=event_min_duration,
        event_min_size=event_min_size,
    )
    del ds
    return event_list


def identify_time_partitions(start_times, end_times, freq: str, time_is_interval_end: bool = True) -> list[dict]:
    """Identify the set of time blocks covered by files.

    The result is a minimal, sorted, and unique set of time partitions.
    'start_times' and end_times can be derived using get_start_end_time_from_filepaths.

    Parameters
    ----------
    start_times : numpy.ndarray
        Array of inclusive start times in datetime64[s] format for each file.
    end_times : numpy.ndarray
        Array of inclusive end times in datetime64[s] format for each file.
    freq : str
        Frequency determining the granularity of candidate blocks.
        Allowed values are {'none', 'hour', 'day', 'month', 'quarter', 'season', 'year'}.
        See `generate_time_blocks` for more details.
    time_is_interval_end : bool
        Whether time corresponds to the end of measurement/accumulation intervals.
        The default is True.

    Returns
    -------
    list of dict
        A list of dictionaries, each containing:

        - `start_time` (numpy.datetime64[s])
            Inclusive start of a time block.
        - `end_time` (numpy.datetime64[s])
            Inclusive end of a time block.

        Only those blocks that overlap at least one file's interval are returned.
        The list is sorted by `start_time` and contains no duplicate blocks.
    """
    # Define files time coverage
    start_time, end_time = start_times.min(), end_times.max()

    # Compute candidate time blocks
    blocks = generate_time_blocks(start_time, end_time, freq=freq, time_is_interval_end=time_is_interval_end)

    # Select time blocks with files
    mask = (blocks[:, 0][:, None] <= end_times) & (blocks[:, 1][:, None] >= start_times)
    blocks = blocks[mask.any(axis=1)]

    # Ensure sorted unique time blocks
    order = np.argsort(blocks[:, 0])
    blocks = np.unique(blocks[order], axis=0)

    # Convert to list of dicts
    list_time_blocks = [{"start_time": start_time, "end_time": end_time} for start_time, end_time in blocks]
    return list_time_blocks


def define_temporal_partitions(filepaths, strategy, parallel, strategy_options, time_is_interval_end=True):
    """Define temporal file processing partitions.

    Parameters
    ----------
    filepaths : list
        List of files paths to be processed

    strategy : str
        Partitioning strategy to apply.

        Supported values are:

        - ``'time_block'`` defines fixed time intervals (e.g. monthly) covering input files.
        - ``'event'`` detect clusters of precipitation ("events").

    parallel : bool
         If True, parallel data loading is used to identify events.

    strategy_options : dict
        Dictionary with strategy-specific parameters:

        If ``strategy == 'time_block'``, supported options are:

        - ``freq``: Time unit for blocks. One of {'year', 'season', 'month', 'day'}.

        See the ``identify_time_partitions`` function for more information.

        If ``strategy == 'event'``, supported options are:

        - ``variable`` : str
            Name of the variable to use to apply the event detection.
        - ``detection_threshold`` : int
            Minimum number of drops to consider a timestep.
        - ``neighbor_min_size`` : int
            Minimum cluster size for merging neighboring events.
        - ``neighbor_time_interval`` : str
            Time window (e.g. "5MIN") to merge adjacent clusters.
        - ``event_max_time_gap`` : str
            Maximum allowed gap (e.g. "6H") within a single event.
        - ``event_min_duration`` : str
            Minimum total duration (e.g. "5MIN") of an event.
        - ``event_min_size`` : int
            Minimum number of records in an event.

        See the ``identify_events`` function for more information.

    time_is_interval_end : bool
        Whether time corresponds to the end of measurement/accumulation intervals.
        Only used when ``strategy == 'time_block'``.
        The default is True.

    Returns
    -------
    list
        A list of dictionaries, each containing:

        - ``start_time``: numpy.datetime64[s]
            Inclusive start of an event or time block.
        - ``end_time``: numpy.datetime64[s]
            Inclusive end of an event or time block.

    Notes
    -----
    The ``'event'`` strategy requires loading data into memory to identify clusters.

    The ``'time_block'`` strategy can operate on metadata alone, without full data loading.

    The ``'event'`` strategy implicitly performs data selection on which files to process !

    The ``'time_block'`` strategy does not performs data selection on which files to process !
    """
    if strategy not in ["time_block", "event"]:
        raise ValueError(f"Unknown strategy: {strategy!r}. Must be 'time_block' or 'event'.")
    if strategy == "event":
        return identify_events(filepaths, parallel=parallel, **strategy_options)

    start_times, end_times = get_start_end_time_from_filepaths(filepaths)
    return identify_time_partitions(
        start_times=start_times,
        end_times=end_times,
        time_is_interval_end=time_is_interval_end,
        **strategy_options,
    )


####----------------------------------------------------------------------------
#### Filepaths partitioning


def _map_files_to_blocks(files_start_time, files_end_time, filepaths, block_starts, block_ends):
    """Map each block start_time to list of overlapping filepaths."""
    # Use broadcasting to create a boolean matrix indicating which files cover which time block
    # Broadcasting: (n_files, n_blocks)
    mask = (files_start_time[:, None] <= block_ends[None, :]) & (files_end_time[:, None] >= block_starts[None, :])
    # Create a list with the a dictionary for each block
    filepaths = np.array(filepaths)
    results = []
    for i, (start, end) in enumerate(zip(block_starts, block_ends, strict=True)):
        indices = np.where(mask[:, i])[0]
        if indices.size > 0:
            results.append(
                {
                    "start_time": start.astype(datetime.datetime),
                    "end_time": end.astype(datetime.datetime),
                    "filepaths": filepaths[indices].tolist(),
                },
            )
    return results


def group_files_by_temporal_partitions(
    temporal_partitions,
    filepaths,
    block_starts_offset=0,
    block_ends_offset=0,
):
    """
    Provide information about the required files for each event.

    For each time block in `temporal_partitions`, the function identifies the `filepaths` that
    overlap such time period. The time blocks of `temporal_partitions` can be adjusted using
    block_starts_offset and block_ends_offset e.g. for resampling applications.

    Parameters
    ----------
    temporal_partitions : list of dict
        List of time blocks, where each time blocks is a dictionary containing at least 'start_time' and 'end_time'
        keys with `numpy.datetime64` values.
    filepaths : list of str
        List of file paths corresponding to data files.
    block_starts_offset: int
        Optional offset (in seconds) to add to time blocks starts.
        Provide negative offset to go back in time.
    block_ends_offset: int
        Optional offset (in seconds) to add to time blocks ends.
        Provide negative offset to go back in time.

    Returns
    -------
    list of dict
        A list where each element is a dictionary containing:

        - 'start_time': Adjusted start time of the event (`datetime.datetime64`).
        - 'end_time': Adjusted end time of the event (`datetime.datetime64`).
        - 'filepaths': List of file paths overlapping with the adjusted event period.

    """
    if len(filepaths) == 0 or len(temporal_partitions) == 0:
        return []

    # Retrieve file start_time and end_time
    files_start_time, files_end_time = get_start_end_time_from_filepaths(filepaths)

    # Retrieve partitions blocks start and end time arrays
    block_starts = np.array([p["start_time"] for p in temporal_partitions]).astype("M8[s]")
    block_ends = np.array([p["end_time"] for p in temporal_partitions]).astype("M8[s]")

    # Add optional offset to blocks' starts/ends (e.g. for resampling)
    block_starts = block_starts + np.asarray(block_starts_offset, dtype="timedelta64[s]")
    block_ends = block_ends + np.asarray(block_ends_offset, dtype="timedelta64[s]")

    # Map filepaths to corresponding time blocks
    list_event_info = _map_files_to_blocks(files_start_time, files_end_time, filepaths, block_starts, block_ends)
    return list_event_info


def group_files_by_time_block(filepaths, freq="day", tolerance_seconds=120, time_is_interval_end=True):
    """
    Organize files by time blocks based on their start and end times.

    If tolerance_seconds is specified, it adds some tolerance to files start and end_time.
    This means that files starting/ending next to the time blocks boundaries will be included in both
    time blocks. This can be useful to deal with imprecise time within files.

    Parameters
    ----------
    filepaths : list of str
        List of file paths to be processed.
    freq: str
        Frequency of the time block. The default frequency is 'day'.
    tolerance_seconds: int
        Tolerance in seconds to subtract/add to files start time and end time.
    time_is_interval_end : bool
        Whether time corresponds to the end of measurement/accumulation intervals.
        The default is True.

    Returns
    -------
    list of dict
        A list where each element is a dictionary containing:

        - 'start_time': Adjusted start time of the event (`datetime.datetime64`).
        - 'end_time': Adjusted end time of the event (`datetime.datetime64`).
        - 'filepaths': List of file paths overlapping with the adjusted event period.

    Notes
    -----
    In the DISDRODB L0C processing chain, a tolerance of 120 seconds is used to account
    for the possible imprecise/drifting time logged by the sensors before it is corrected.
    """
    # Empty filepaths list return a dictionary
    if len(filepaths) == 0:
        return []

    # Retrieve file start_time and end_time
    files_start_time, files_end_time = get_start_end_time_from_filepaths(filepaths)

    # Add tolerance to account for imprecise time logging by the sensors
    # - Example: timestep 23:59:30 might be 00.00 and goes into the next day file ...
    files_start_time = files_start_time - np.array(tolerance_seconds, dtype="m8[s]")
    files_end_time = files_end_time + np.array(tolerance_seconds, dtype="m8[s]")

    # Identify candidate blocks
    temporal_partitions = identify_time_partitions(
        start_times=files_start_time,
        end_times=files_end_time,
        freq=freq,
        time_is_interval_end=time_is_interval_end,
    )
    block_starts = np.array([b["start_time"] for b in temporal_partitions]).astype("M8[s]")
    block_ends = np.array([b["end_time"] for b in temporal_partitions]).astype("M8[s]")

    # Map filepaths to corresponding time blocks
    list_event_info = _map_files_to_blocks(files_start_time, files_end_time, filepaths, block_starts, block_ends)
    return list_event_info
