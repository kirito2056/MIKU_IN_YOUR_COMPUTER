import { contextBridge, ipcRenderer } from 'electron';

contextBridge.exposeInMainWorld('miku', {
  setClickThrough: (ignore: boolean) => {
    ipcRenderer.send('miku:set-click-through', ignore === true);
  },
  onPerchTarget: (callback: (target: unknown) => void) => {
    const listener = (_event: unknown, target: unknown) => callback(target);
    ipcRenderer.on('miku:perch-target', listener);
    void ipcRenderer.invoke('miku:perch-target').then(callback);
    return () => {
      ipcRenderer.removeListener('miku:perch-target', listener);
    };
  },
  setPerchFeet: (feet: { id: string; from: number; to: number }) => {
    ipcRenderer.send('miku:perch-feet', feet);
  },
});
