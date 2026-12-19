'use strict';

const palettes = [
  { id: 'ochre', name: 'Ochre' },
  { id: 'tide', name: 'Tide' },
  { id: 'dusk', name: 'Dusk' },
];

const art = document.querySelector('#art');
const label = document.querySelector('#palette-name');
const next = document.querySelector('#next-palette');
let active = 0;

next.addEventListener('click', () => {
  active = (active + 1) % palettes.length;
  art.dataset.palette = palettes[active].id;
  label.textContent = palettes[active].name;
});
next.hidden = false;
