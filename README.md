# Virtual Music

Play a hand-drawn piano keyboard with your webcam.

## Prototype 001

This first experiment focuses on finding a hand-drawn keyboard in the camera feed.

- Start the webcam preview.
- Click the four outer corners of the drawn keyboard, clockwise from the top-left.
- The selected quadrilateral is perspective-corrected into a flat working surface.
- Dark vertical strokes are detected as white-key dividers.
- Filled dark areas near the top of each key are classified as black keys.
- The preview overlays the detected divisions and temporary key indices.

The detector is intentionally heuristic at this stage. It is designed to give us something measurable to test against real drawings, not to recognize every possible sketch perfectly yet.

## Development

Requires a modern browser with webcam access (localhost or HTTPS).

```bash
npm install
npm run dev
```

Then open the local URL printed by Vite and allow camera access.
