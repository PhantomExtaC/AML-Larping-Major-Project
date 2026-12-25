import { expect, test } from 'vitest'
import { next } from './state'

test('only allows actions that make sense', () => {
  expect(next('idle', 'start')).toBeUndefined()
  expect(next('created', 'start')).toBe('running')
  expect(next('paused', 'start')).toBe('running')
  expect(next('stopped', 'pause')).toBeUndefined()
})
