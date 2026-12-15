// a fixture: a time-domain filter written from habit, with no reason (check_time_filters.cmake must refuse it)
#include "nxr/spectral/line/filters.h"
Eigen::MatrixXd smooth(const Eigen::MatrixXd& x, nxr::spectral::filters::FilterOptions o) { return nxr::spectral::filters::lowpass(x, 40.0, o); }
