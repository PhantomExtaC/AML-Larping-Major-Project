import { expect, test } from 'vitest'
import { pushBounded } from './ringBuffer'

test('keeps the newest item first and drops the oldest', () => {
  expect(pushBounded([2, 1], 3, 2)).toEqual([3, 2])
})
