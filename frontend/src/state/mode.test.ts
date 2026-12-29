import { expect, test } from 'vitest'
import { getDemo, setDemo } from './mode'

test('the mode is shared', () => {
  setDemo(false)
  expect(getDemo()).toBe(false)
  setDemo(true)
})
