/**
 * THE CORE'S CLASSES, as types only. The charts never import the WebAssembly module: the page loads it and hands its objects in. This file is the one
 * place the path to the core's declarations is written (a relative path into this repository); a published package would point it at the core's
 * package instead.
 */
export type { Manifold, Field, Selection, Operator, Instance, Node, DeviceArray, NxrArray, Dtype } from '../../../bindings/wasm-io/js/core'
export type { Core, Composition } from '../../../bindings/wasm-io/js/core'
