export const WORLD_TOOL_SPECS: readonly Record<string, unknown>[] = [
  {
    type: 'function',
    function: {
      name: 'setup_world',
      description:
        'Create the world you will act in. Give the path of the first image, the view you start from, and a description ' +
        'of the world: the kind of place it is, and anything that exists in it that the image does not show. The system ' +
        'keeps the world\'s contents and layout in its own memory and decides where unseen things are, so do not say where ' +
        'they are; you will have to find them. A description that names a place that holds things (pantry, cupboard, shelf, ' +
        'drawer, fridge) or says what is "stocked with" or "kept in" somewhere is refused. It does not see your goal, so do ' +
        'not describe your goal. Returns at once; ' +
        'call get_world to wait until the world is ready.',
      parameters: {
        type: 'object',
        properties: {
          description: {
            type: 'string',
            description: 'What kind of place the world is and what else exists in it beyond the image.',
          },
          initial_image_path: {
            type: 'string',
            description: 'Path of the image you start from.',
          },
        },
        required: ['description', 'initial_image_path'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'render_action',
      description:
        'Do one action in the world and get a clip of what happens, 8 to 20 seconds long; the system chooses the ' +
        'length. Give one concrete first-person action that fits one clip: look in a direction, walk a few steps, open ' +
        'or close something, pick one thing up, put it down. Describe only the movement and where to look, with no intention at all: ' +
        'never say why, what you are looking for or what you expect. The system shows what happens in the world as it is, which ' +
        'may differ from what you expect. A clip takes about ten minutes. Returns at once; call get_world to wait for ' +
        'the clip. Only one action can be rendered at a time.',
      parameters: {
        type: 'object',
        properties: {
          world_id: {
            type: 'string',
          },
          action: {
            type: 'string',
            description: 'The one action to do, in plain words.',
          },
        },
        required: ['world_id', 'action'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'get_world',
      description:
        'Get the state of the world: whether it is ready or making a clip, and for each action you asked ' +
        'for, whether its clip was made, how long it is, whether the action was shown in full, and whether the system ' +
        'kept a clip it was not satisfied with. With wait_seconds it waits until the world is ready or the clip being made ' +
        'is finished, which is the way to wait.',
      parameters: {
        type: 'object',
        properties: {
          world_id: {
            type: 'string',
          },
          wait_seconds: {
            type: 'integer',
            description: 'Wait up to this long for the world to become ready or the clip to finish.',
            minimum: 0,
            maximum: 280,
          },
        },
        required: ['world_id'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'finish_world',
      description:
        'Join all the clips made so far into one video and return its path. Call it once, when you are ' +
        'done acting.',
      parameters: {
        type: 'object',
        properties: {
          world_id: {
            type: 'string',
          },
        },
        required: ['world_id'],
      },
    },
  },
]

const ARTICLES =
  'the|a|an|my|your|his|her|its|their|our|it|them|him|me|us|you|that|this|these|those|each|every|one|both|either|' +
  'another|left|right|front|back|\\d+'

const INTENT_PATTERNS: readonly RegExp[] = [
  new RegExp(`\\bto\\s+(?!(?:${ARTICLES})\\b)[a-z]+`, 'i'),
  new RegExp(
    '\\b(?:look(?:ing)?|search(?:ing)?|scan(?:ning)?|peek(?:ing)?|rummag(?:e|ing)|feel(?:ing)?|wait(?:ing)?)\\b' +
    '(?:\\s+\\w+){0,10}?\\s+for\\b(?!\\s+\\d)(?!\\s+(?:a|the)\\s+(?:moment|second|few|while|bit|minute|short|long))',
    'i',
  ),
  new RegExp(
    '\\b(?:in order|so (?:that|the|a|an|it|they|you|we|i|water|there|everything)|because|since|in case|hoping|hope|' +
    'expect(?:ing)?|want(?:s|ed)?|need(?:s|ed)?|trying|goal|purpose|intend(?:ing)?|in search of)\\b',
    'i',
  ),
  /\b(?:find|finding|locate|search|searching|seek|retrieve|check (?:if|whether|that|for))\b/i,
]

export const EXAMPLE_ACTION = 'Open the cabinet door under the sink and look inside.'

const PLACE_PATTERNS: readonly RegExp[] = [
  new RegExp(
    '\\b(?:pantr(?:y|ies)|cupboards?|shel(?:f|ves)|shelving|drawers?|fridges?|refrigerators?|freezers?|closets?|' +
    'wardrobes?|cellars?|basements?|attics?|garages?|larders?|storerooms?|store rooms?|sheds?)\\b',
    'i',
  ),
  /\b(?:stocked|stored|kept|filled|hidden|tucked|stashed|located|placed|put|found|inside|within|behind|beneath|underneath)\b/i,
  /\bcabinets?\b(?:\s+\w+){0,3}?\s+(?:with|holding|containing|full of|that (?:hold|contain))\b/i,
]

export const EXAMPLE_DESCRIPTION =
  'A small workshop with a bench and a clamp. It also has a hand drill, a box of screws and a tape measure.'

function collapseMatch(raw: string): string {
  return raw.trim().split(/\s+/).filter(Boolean).join(' ').slice(0, 40)
}

/**
 * The phrase in `action` that states an intention (a purpose, a reason, something sought or expected), or `null`.
 */
export function intentIn(action: string): string | null {
  for (const pattern of INTENT_PATTERNS) {
    const match = pattern.exec(action)
    if (match) return collapseMatch(match[0])
  }
  return null
}

export function intentMessage(phrase: string): string {
  return (
    `Describe only what to do with your body and where to look, with no intention at all. "${phrase}" states a purpose, a ` +
    `reason or something you are seeking. Say the movement and where to look instead, for example "${EXAMPLE_ACTION}"`
  )
}

/**
 * The phrase in `description` that names a place or ties a thing to one, or `null`.
 */
export function placeIn(description: string): string | null {
  for (const pattern of PLACE_PATTERNS) {
    const match = pattern.exec(description)
    if (match) return collapseMatch(match[0])
  }
  return null
}

export function placeMessage(phrase: string): string {
  return (
    `Describe what exists, not where it is or what it is kept in. "${phrase}" names a place or ties a thing to one, and the ` +
    'system decides where things are. Say only that a thing exists and what it is like, for example ' +
    `"${EXAMPLE_DESCRIPTION}"`
  )
}
