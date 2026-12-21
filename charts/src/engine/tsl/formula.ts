/**
 * THE FORMULA LANGUAGE of an `expression` operator (the operations library's analytic expression): a formula in named variables, which are the coordinates
 * of the manifold the expression lies on. This parses it to a tree; `describedComposition` compiles the tree to one shader expression. Pure: no GPU, no three.
 *
 *   numbers (1, 2.5, 1e-3), names, + - * / ^ (power, right-associative), unary -, parentheses;
 *   functions sin cos tan asin acos atan sinh cosh tanh exp log log10 sqrt abs floor ceil sign (one argument), atan2 pow min max hypot (two);
 *   constants pi and e (not variables).
 *
 * Precedence is the core's: `-x^2` is -(x^2), and the exponent of `^` may carry a sign (`2^-1`).
 */

export type Formula =
  | { kind: 'number'; value: number }
  | { kind: 'variable'; name: string }
  | { kind: 'negate'; argument: Formula }
  | { kind: 'binary'; operator: '+' | '-' | '*' | '/' | '^'; left: Formula; right: Formula }
  | { kind: 'call'; name: string; arguments: Formula[] }

export const UNARY_FUNCTIONS = ['sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'exp', 'log', 'log10', 'sqrt', 'abs', 'floor', 'ceil', 'sign'] as const
export const BINARY_FUNCTIONS = ['atan2', 'pow', 'min', 'max', 'hypot'] as const

export interface ParsedFormula { root: Formula; /** the variables it reads, sorted, each once (constants excluded) */ variables: string[] }

/** a formula parsed; an Error naming the position and what was expected */
export function parseFormula(text: string): ParsedFormula {
  let at = 0
  const fail = (expected: string, position = at): never => { throw new Error(`the expression '${text}': at ${position}, expected ${expected}`) }
  const skip = () => { while (at < text.length && /\s/.test(text[at]!)) at++ }
  const eat = (c: string): boolean => { skip(); if (text[at] === c) { at++; return true } return false }

  const sum = (): Formula => {
    let left = product()
    for (;;) {
      if (eat('+')) left = { kind: 'binary', operator: '+', left, right: product() }
      else if (eat('-')) left = { kind: 'binary', operator: '-', left, right: product() }
      else return left
    }
  }
  const product = (): Formula => {
    let left = signed()
    for (;;) {
      if (eat('*')) left = { kind: 'binary', operator: '*', left, right: signed() }
      else if (eat('/')) left = { kind: 'binary', operator: '/', left, right: signed() }
      else return left
    }
  }
  const signed = (): Formula => {
    if (eat('-')) return { kind: 'negate', argument: signed() }
    if (eat('+')) return signed()
    return power()
  }
  const power = (): Formula => {
    const base = primary()
    if (eat('^')) return { kind: 'binary', operator: '^', left: base, right: signed() }
    return base
  }
  const primary = (): Formula => {
    skip()
    if (at >= text.length) return fail('a number, a name or \'(\'')
    if (eat('(')) {
      const inner = sum()
      if (!eat(')')) fail('\')\'')
      return inner
    }
    const c = text[at]!
    if (/[0-9.]/.test(c)) {
      const m = /^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/.exec(text.slice(at))
      if (!m) return fail('a number')
      at += m[0].length
      return { kind: 'number', value: Number(m[0]) }
    }
    if (/[A-Za-z_]/.test(c)) {
      const start = at
      while (at < text.length && /[A-Za-z0-9_]/.test(text[at]!)) at++
      const name = text.slice(start, at)
      if (eat('(')) {
        const args = [sum()]
        while (eat(',')) args.push(sum())
        if (!eat(')')) fail(`')' closing ${name}(`)
        const one = (UNARY_FUNCTIONS as readonly string[]).includes(name), two = (BINARY_FUNCTIONS as readonly string[]).includes(name)
        if (!one && !two) return fail(`a known function (${name} is not one)`, start)
        if ((one && args.length !== 1) || (two && args.length !== 2)) return fail(`${name} with ${one ? 'one argument' : 'two arguments'}`, start)
        return { kind: 'call', name, arguments: args }
      }
      if (name === 'pi') return { kind: 'number', value: Math.PI }
      if (name === 'e') return { kind: 'number', value: Math.E }
      return { kind: 'variable', name }
    }
    return fail('a number, a name or \'(\'')
  }

  const root = sum()
  skip()
  if (at !== text.length) fail('an operator or the end')
  const found = new Set<string>()
  const visit = (f: Formula): void => {
    if (f.kind === 'variable') found.add(f.name)
    else if (f.kind === 'negate') visit(f.argument)
    else if (f.kind === 'binary') { visit(f.left); visit(f.right) }
    else if (f.kind === 'call') f.arguments.forEach(visit)
  }
  visit(root)
  return { root, variables: [...found].sort() }
}
