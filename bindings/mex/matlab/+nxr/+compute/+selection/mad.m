function s = mad(x)
%NXR.COMPUTE.SELECTION.MAD  The robust SD of a 1-D series: 1.4826 * median |x - median(x)| (nxr::selection::mad).
%   s = nxr.compute.selection.mad(x)
    arguments
        x {mustBeNumeric}
    end
    s = nxr_compute('compute.selection.mad', x);
end
