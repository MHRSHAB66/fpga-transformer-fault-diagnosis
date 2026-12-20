# FAILED GUI experiment

The GUI process could not bind 127.0.0.1:50907 (WinError 10013: inside the Windows-reserved UDP range 50872-50971), so NO GUI ran in this run. The client still published datagrams to the dead port. The run is valid only as an extra native + TCP + 2xUDP run (results unchanged by the GUI); it is NOT GUI evidence. Repeated as s6b with --gui-port 50860.
