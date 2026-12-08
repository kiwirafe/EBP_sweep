Major Improvements

Minor Improvements:
1. Fixed an API compatibility issue with `fpdf2` in `reporting.py`.
2. Fixed incorrect handling of folding uncertainties in `timing.py`.
3. Fixed a period formatting error in `batman_fit.py`.
4. Fixed incorrect handling of failed eclipse-fitting in `timing.py`.
5. Fixed incorrect handling of failed eclipse timing measurements in `timing.py`.
6. Fixed incorrect handling of failed spline-fitting in `timing.py`
7. Fixed incorrect handling of global eclipse fitting uncertainties in `timing.py`


Unresolved Issues:
1. Existing code fails on stars with long orbital periods (e.g. TIC 293225466, 172 days).
2. Existing code fails on stars with short orbital periods (e.g. TIC 7854182, 0.866 days).
