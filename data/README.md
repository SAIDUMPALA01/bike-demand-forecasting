# Data

`bike_hourly.csv` is the hourly file of the **UCI Bike Sharing dataset**: rentals per hour from the Capital Bikeshare scheme in Washington, DC, for 2011 and 2012, with calendar and weather columns.

- Citation: Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
- Introductory paper: H. Fanaee-T and J. Gama (2013), *Event labeling combining ensemble detectors and background knowledge*, Progress in Artificial Intelligence.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). The file is unmodified (17,379 rows). It was obtained from a mirror of the same file because the UCI site wasn't reachable from the build environment.

Notes:

- `temp`, `atemp`, `hum` and `windspeed` are normalised by the dataset authors (for example, temp = (t + 8) / 47 in °C).
- 165 hours are missing. The smallest count is 1 and most gaps fall between 2am and 5am, so hours with no rentals were left out. The two longest gaps (36 and 22 hours) are system shutdowns, one of them Hurricane Sandy (29–30 October 2012). `complete_hours()` fills them with 0 and flags them.
- Weather columns are *observed* weather. A real day-ahead forecaster would only have a weather forecast, so models that use these columns are reported as an upper bound.
