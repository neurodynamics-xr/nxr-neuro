import { describe, it, expect } from 'vitest'
import { parseFormula } from './formula'

describe('the formula language', () => {
  it('reads the variables it names, sorted, each once, with pi and e constants', () => {
    expect(parseFormula('z / 50 * cos(3 * atan2(y, x)) + pi - e').variables).toEqual(['x', 'y', 'z'])
  })
  it('binds - below ^ (-x^2 is -(x^2)) and allows a signed exponent, as the core does', () => {
    expect(parseFormula('-x^2').root).toEqual({ kind: 'negate', argument: { kind: 'binary', operator: '^', left: { kind: 'variable', name: 'x' }, right: { kind: 'number', value: 2 } } })
    expect(parseFormula('2^-1').root).toMatchObject({ kind: 'binary', operator: '^', right: { kind: 'negate' } })
    expect(parseFormula('2^3^2').root).toMatchObject({ right: { kind: 'binary', operator: '^' } })   // right-associative
  })
  it('refuses an unknown function, a wrong count of arguments and a stray character, naming the position', () => {
    expect(() => parseFormula('foo(x)')).toThrow(/at 0, expected a known function \(foo is not one\)/)
    expect(() => parseFormula('atan2(x)')).toThrow(/atan2 with two arguments/)
    expect(() => parseFormula('sin(x, y)')).toThrow(/sin with one argument/)
    expect(() => parseFormula('x + ')).toThrow(/expected a number, a name or '\('/)
    expect(() => parseFormula('x $')).toThrow(/expected an operator or the end/)
  })
  it('reads 1e-3 and .5 as numbers', () => {
    expect(parseFormula('1e-3 + .5').root).toMatchObject({ left: { value: 0.001 }, right: { value: 0.5 } })
  })
})
