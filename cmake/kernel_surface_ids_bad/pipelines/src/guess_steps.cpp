// the guard's twin: a kernel matched to a surface by its vertex count (must FAIL)
bool on_input(long kernelVertices, long inputVertices) {
  if (kernelVertices == inputVertices) return true;
  return false;
}
