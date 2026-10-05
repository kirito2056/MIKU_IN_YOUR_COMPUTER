import { contextBridge, ipcRenderer } from 'electron';

contextBridge.exposeInMainWorld('miku', {
  setClickThrough: (ignore: boolean) => {
    ipcRenderer.send('miku:set-click-through', ignore === true);
  },
});
