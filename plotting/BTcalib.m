function varargout = BTcalib(varargin)
% BTCALIB MATLAB code for BTcalib.fig
%      BTCALIB, by itself, creates a new BTCALIB or raises the existing
%      singleton*.
%
%      H = BTCALIB returns the handle to a new BTCALIB or the handle to
%      the existing singleton*.
%
%      BTCALIB('CALLBACK',hObject,eventData,handles,...) calls the local
%      function named CALLBACK in BTCALIB.M with the given input arguments.
%
%      BTCALIB('Property','Value',...) creates a new BTCALIB or raises the
%      existing singleton*.  Starting from the left, property value pairs are
%      applied to the GUI before BTcalib_OpeningFcn gets called.  An
%      unrecognized property name or invalid value makes property application
%      stop.  All inputs are passed to BTcalib_OpeningFcn via varargin.
%
%      *See GUI Options on GUIDE's Tools menu.  Choose "GUI allows only one
%      instance to run (singleton)".
%
% See also: GUIDE, GUIDATA, GUIHANDLES

% Edit the above text to modify the response to help BTcalib

% Last Modified by GUIDE v2.5 11-Oct-2018 09:19:24

% Begin initialization code - DO NOT EDIT
gui_Singleton = 1;
gui_State = struct('gui_Name',       mfilename, ...
                   'gui_Singleton',  gui_Singleton, ...
                   'gui_OpeningFcn', @BTcalib_OpeningFcn, ...
                   'gui_OutputFcn',  @BTcalib_OutputFcn, ...
                   'gui_LayoutFcn',  [] , ...
                   'gui_Callback',   []);
if nargin && ischar(varargin{1})
    gui_State.gui_Callback = str2func(varargin{1});
end

if nargout
    [varargout{1:nargout}] = gui_mainfcn(gui_State, varargin{:});
else
    gui_mainfcn(gui_State, varargin{:});
end
% End initialization code - DO NOT EDIT


% --- Executes just before BTcalib is made visible.
function BTcalib_OpeningFcn(hObject, eventdata, handles, varargin)
% This function has no output args, see OutputFcn.
% hObject    handle to figure
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
% varargin   command line arguments to BTcalib (see VARARGIN)

% Choose default command line output for BTcalib

handles.output = hObject;

handles.mode      = 'disconnected';
handles.serialObj = [];

dataPackage = [{'<no data>'},repmat({repmat(' ',1,21)},1,24)];

set(handles.text_dataStream,'String',dataPackage);
set(handles.text_acquisitionFreq,'UserData',NaN(1,51));

% -------------------------------------------------------------------------

handles.folderName = cd;

handles.numValues = 250;

sensorData = NaN(6,handles.numValues);
set(handles.figure1,'UserData',sensorData);

axes(handles.axes_x1);
handles.upperLimitX1   = line([1 handles.numValues],[ 128  128],'Color',[1 0 0]);
hold on
handles.lowerLimitX1   = line([1 handles.numValues],[-127 -127],'Color',[1 0 0]);
handles.zeroLineX1     = line([1 handles.numValues],[0 0],'Color',[0.6 0.6 0.6]);
handles.velocityX1Line = line(1:handles.numValues,sensorData(1,:),'Color',[0 0 1]);

axes(handles.axes_y1);
handles.upperLimitY1   = line([1 handles.numValues],[ 128  128],'Color',[1 0 0]);
hold on
handles.lowerLimitY1   = line([1 handles.numValues],[-127 -127],'Color',[1 0 0]);
handles.zeroLineY1     = line([1 handles.numValues],[0 0],'Color',[0.6 0.6 0.6]);
handles.velocityY1Line = line(1:handles.numValues,sensorData(2,:),'Color',[0 0 1]);

axes(handles.axes_q1);
handles.quality1Line   = line(1:handles.numValues,sensorData(3,:),'Color',[0 0 1]);

axes(handles.axes_x2);
handles.upperLimitX2   = line([1 handles.numValues],[ 128  128],'Color',[1 0 0]);
hold on
handles.lowerLimitX2   = line([1 handles.numValues],[-127 -127],'Color',[1 0 0]);
handles.zeroLineX2     = line([1 handles.numValues],[0 0],'Color',[0.6 0.6 0.6]);
handles.velocityX2Line = line(1:handles.numValues,sensorData(4,:),'Color',[0 0 1]);

axes(handles.axes_y2);
handles.upperLimitY2   = line([1 handles.numValues],[ 128  128],'Color',[1 0 0]);
hold on
handles.lowerLimitY2   = line([1 handles.numValues],[-127 -127],'Color',[1 0 0]);
handles.zeroLineY2     = line([1 handles.numValues],[0 0],'Color',[0.6 0.6 0.6]);
handles.velocityY2Line = line(1:handles.numValues,sensorData(5,:),'Color',[0 0 1]);

axes(handles.axes_q2);
handles.quality2Line   = line(1:handles.numValues,sensorData(6,:),'Color',[0 0 1]);

set([handles.axes_x1,handles.axes_y1,handles.axes_q1,...
     handles.axes_x2,handles.axes_y2,handles.axes_q2],...
     'XLim',[0 handles.numValues+1]);

% -------------------------------------------------------------------------

% colormap('gray');

initBitmap = ones(30,30,'uint8') * 127;

axes(handles.axes_v1);

handles.hImage1 = imshow(initBitmap);
hold on
plot([0.5 30.5],[15.5 15.5],'Color',[1 0 0]);
plot([15.5 15.5],[0.5 30.5],'Color',[1 0 0]);
plot(15.5,15.5,'Marker','o','MarkerEdgeColor',[1 0 0],'MarkerFaceColor',[1 0 0]);

set(handles.axes_v1,'YDir','normal','XTick',[],'YTick',[]);
axis(handles.axes_v1,'image');

axes(handles.axes_v2);

handles.hImage2 = imshow(initBitmap);
hold on
plot([0.5 30.5],[15.5 15.5],'Color',[1 0 0]);
plot([15.5 15.5],[0.5 30.5],'Color',[1 0 0]);
plot(15.5,15.5,'Marker','o','MarkerEdgeColor',[1 0 0],'MarkerFaceColor',[1 0 0]);

set(handles.axes_v2,'YDir','normal','XTick',[],'YTick',[]);
axis(handles.axes_v2,'image');

% -------------------------------------------------------------------------

ports = getAvailableComPort();

for iPort = 1:size(ports,1)

    uimenu(handles.menu_connectTo,'Label',ports{iPort},...
                                  'Callback',{@menu_connectCOMPort,handles});

end

% % Webcam-related (safe defaults)
% handles.cam = [];
% handles.camTimer = [];
% handles.camName = '';
% guidata(hObject,handles);

handles.vid = [];   % IAT video object (if you choose Option B)
guidata(hObject,handles);

% --- Outputs from this function are returned to the command line.
function varargout = BTcalib_OutputFcn(hObject, eventdata, handles)
% varargout  cell array for returning output args (see VARARGOUT);
% hObject    handle to figure
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Get default command line output from handles structure
varargout{1} = handles.output;


% --------------------------------------------------------------------
function menu_connection_Callback(hObject, eventdata, handles)
% hObject    handle to menu_connection (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_connectTo_Callback(hObject, eventdata, handles)
% hObject    handle to menu_connectTo (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_disconnect_Callback(hObject, eventdata, handles)
% hObject    handle to menu_disconnect (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

if strcmp(handles.serialObj.Status,'open')

    fclose(handles.serialObj);

end

delete(handles.serialObj);
handles.serialObj = [];

handles.mode = 'disconnected';

set(handles.menu_connectTo,               'Enable','on');
set(handles.menu_disconnect,              'Enable','off');
set(handles.menu_parameters,              'Enable','off');
set(handles.menu_info,                    'Enable','off');
set(handles.togglebutton_startAcquisition,'Enable','off');

set(get(handles.uibuttongroup_modes,'Children'),'Enable','off');
set(get(handles.uipanel_parameters, 'Children'),'Enable','off');

set(handles.text_triggerFPS,'BackgroundColor',[1 153/255 153/255]);

resetData(handles);

guidata(hObject,handles);

% --------------------------------------------------------------------
function menu_parameters_Callback(hObject, eventdata, handles)
% hObject    handle to menu_parameters (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_sensorOrientation_Callback(hObject, eventdata, handles)
% hObject    handle to menu_sensorOrientation (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_divider_Callback(hObject, eventdata, handles)
% hObject    handle to menu_divider (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_sensorResolution_Callback(hObject, eventdata, handles)
% hObject    handle to menu_sensorResolution (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% % --- Executes on button press in togglebutton_startAcquisition.
% function togglebutton_startAcquisition_Callback(hObject, eventdata, handles)
% % hObject    handle to togglebutton_startAcquisition (see GCBO)
% % eventdata  reserved - to be defined in a future version of MATLAB
% % handles    structure with handles and user data (see GUIDATA)
%
% if get(hObject,'Value')
%
%     set(hObject,'String','Stop acquisition');
%
%     set(handles.text_acquisitionFreq,'UserData',NaN(1,51));
%     set(get(handles.uibuttongroup_modes,'Children'),'Enable','off');
%     set(handles.menu_connection,'Enable','off');
%
%     resetData(handles);
%
%     tic;
%
%     fopen(handles.serialObj);
%
% else
%
%     set(hObject,'String','Start acquisition');
%
%     set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
%     set(handles.menu_connection,'Enable','on');
%
%     fclose(handles.serialObj);
%
% end

%
% function togglebutton_startAcquisition_Callback(hObject, eventdata, handles)
% % hObject    handle to togglebutton_startAcquisition (see GCBO)
% % eventdata  reserved - to be defined in a future version of MATLAB
% % handles    structure with handles and user data (see GUIDATA)
%
% if get(hObject,'Value')
%     % ---- START ACQUISITION ----
%     set(hObject,'String','Stop acquisition');
%
%     set(handles.text_acquisitionFreq,'UserData',NaN(1,51));
%     set(get(handles.uibuttongroup_modes,'Children'),'Enable','off');
%     set(handles.menu_connection,'Enable','off');
%
%     resetData(handles);
%     tic;   % used by FPS estimation
%
%     if strcmp(handles.mode,'pcCamera')
%         % ---------- Webcam path ----------
%         try
%             names = webcamlist;
%             if isempty(names)
%                 errordlg('No webcams detected by MATLAB (webcamlist is empty).');
%                 % revert UI
%                 set(hObject,'Value',0); set(hObject,'String','Start acquisition');
%                 set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
%                 set(handles.menu_connection,'Enable','on');
%                 guidata(hObject,handles);
%                 return;
%             end
%
%             % Choose camera (first available or saved choice)
%             if ~isfield(handles,'camName') || isempty(handles.camName)
%                 handles.camName = names{1};
%             end
%             handles.cam = webcam(handles.camName);
%             % Optional: handles.cam.Resolution = '640x480';
%
%             % Seed images so axes dimensions are correct
%             frame = snapshot(handles.cam);
%             if size(frame,3)==3, frame = rgb2gray(frame); end
%             strip = imresize(frame, [30 60], 'bilinear');
%             set(handles.hImage1,'CData',uint8(strip(:,1:30)));
%             set(handles.hImage2,'CData',uint8(strip(:,31:60)));
%             axis(handles.axes_v1,'image'); axis(handles.axes_v2,'image');
%
%             % Create & start timer (~25 FPS)
%             handles.camTimer = timer( ...
%                 'ExecutionMode','fixedSpacing', ...
%                 'Period', 0.04, ...
%                 'TimerFcn', @(~,~) pcCamTick([],[],handles.figure1));
%             start(handles.camTimer);
%
%             guidata(hObject,handles);   % save cam & timer in handles
%
%         catch camErr
%             errordlg(sprintf('Failed to start camera: %s', camErr.message));
%             % Cleanup + revert UI
%             try, if ~isempty(handles.camTimer) && isvalid(handles.camTimer), stop(handles.camTimer); delete(handles.camTimer); end; end
%             try, if ~isempty(handles.cam), clear handles.cam; end; end
%             handles.cam = []; handles.camTimer = [];
%             set(hObject,'Value',0); set(hObject,'String','Start acquisition');
%             set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
%             set(handles.menu_connection,'Enable','on');
%             guidata(hObject,handles);
%             return;
%         end
%
%     else
%         % ---------- Serial path (existing behavior) ----------
%         if ~isempty(handles.serialObj) && strcmp(handles.serialObj.Status,'closed')
%             fopen(handles.serialObj);
%         end
%     end
%
% else
%     % ---- STOP ACQUISITION ----
%     set(hObject,'String','Start acquisition');
%
%     set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
%     set(handles.menu_connection,'Enable','on');
%
%     if strcmp(handles.mode,'pcCamera')
%         % ---------- Stop webcam ----------
%         try
%             if ~isempty(handles.camTimer) && isvalid(handles.camTimer)
%                 stop(handles.camTimer); delete(handles.camTimer);
%             end
%         end
%         handles.camTimer = [];
%         try
%             if ~isempty(handles.cam)
%                 clear handles.cam;    % releases webcam
%             end
%         end
%         handles.cam = [];
%         guidata(hObject,handles);
%     else
%         % ---------- Stop serial ----------
%         if ~isempty(handles.serialObj) && strcmp(handles.serialObj.Status,'open')
%             fclose(handles.serialObj);
%         end
%     end
% end
%
%
%
%
% guidata(hObject,handles);



function togglebutton_startAcquisition_Callback(hObject, eventdata, handles)
% hObject    handle to togglebutton_startAcquisition (see GCBO)

if get(hObject,'Value')
    % ---- START ACQUISITION ----
    set(hObject,'String','Stop acquisition');

    set(handles.text_acquisitionFreq,'UserData',NaN(1,51));
    set(get(handles.uibuttongroup_modes,'Children'),'Enable','off');
    set(handles.menu_connection,'Enable','off');

    resetData(handles);
    tic;   % used by FPS estimation

    if strcmp(handles.mode,'pcCamera')
        % ---------- IAT / videoinput path (USB camera) ----------
        try
            % Choose adaptor per OS
            if ispc
                adaptor = 'winvideo';
            elseif ismac
                adaptor = 'macvideo';
            else
                adaptor = 'linuxvideo';
            end

            % Check adaptor installed
            A = imaqhwinfo;
            if ~any(strcmpi(A.InstalledAdaptors, adaptor))
                errordlg(sprintf('Image Acquisition adaptor "%s" is not installed.', adaptor));
                set(hObject,'Value',0); set(hObject,'String','Start acquisition');
                set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
                set(handles.menu_connection,'Enable','on');
                guidata(hObject,handles);
                return;
            end

            dev = imaqhwinfo(adaptor);
            if isempty(dev.DeviceInfo)
                errordlg('No video devices found for the selected adaptor.');
                set(hObject,'Value',0); set(hObject,'String','Start acquisition');
                set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
                set(handles.menu_connection,'Enable','on');
                guidata(hObject,handles);
                return;
            end

            deviceID = 1;  % change if you need a different camera
            % You can set a specific format, e.g.: 'RGB24_640x480'
            % formats = dev.DeviceInfo(deviceID).SupportedFormats
            handles.vid = videoinput(adaptor, deviceID);
            handles.vid.ReturnedColorSpace = 'rgb';
            triggerconfig(handles.vid, 'manual');
            handles.vid.FramesPerTrigger = 1;
            handles.vid.TriggerRepeat    = Inf;

            start(handles.vid);  % start streaming

            % Seed images so axes dimensions are correct
            frame = getsnapshot(handles.vid);           % MxNx3 uint8
            gray  = rgb2gray(frame);
            strip = imresize(gray, [30 60], 'bilinear');
            set(handles.hImage1,'CData',uint8(strip(:,1:30)));
            set(handles.hImage2,'CData',uint8(strip(:,31:60)));
            axis(handles.axes_v1,'image'); axis(handles.axes_v2,'image');

            % Create & start timer (~25 FPS)
            handles.camTimer = timer( ...
                'ExecutionMode','fixedSpacing', ...
                'BusyMode','drop', ...
                'Period', 0.04, ...
                'TimerFcn', @(~,~) pcCamTick_IAT([],[],handles.figure1));
            start(handles.camTimer);

            guidata(hObject,handles);

        catch camErr
            errordlg(sprintf('Failed to start video device: %s', camErr.message));
            % Cleanup + revert UI
            try, if ~isempty(handles.camTimer) && isvalid(handles.camTimer), stop(handles.camTimer); delete(handles.camTimer); end; end
            try, if isfield(handles,'vid') && ~isempty(handles.vid) && isvalid(handles.vid), stop(handles.vid); delete(handles.vid); end; end
            handles.camTimer = []; handles.vid = [];
            set(hObject,'Value',0); set(hObject,'String','Start acquisition');
            set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
            set(handles.menu_connection,'Enable','on');
            guidata(hObject,handles);
            return;
        end

    else
        % ---------- Serial path (existing behavior) ----------
        if ~isempty(handles.serialObj) && strcmp(handles.serialObj.Status,'closed')
            fopen(handles.serialObj);
        end
    end

else
    % ---- STOP ACQUISITION ----
    set(hObject,'String','Start acquisition');

    set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
    set(handles.menu_connection,'Enable','on');

    if strcmp(handles.mode,'pcCamera')
        % ---------- Stop USB camera ----------
        try
            if ~isempty(handles.camTimer) && isvalid(handles.camTimer)
                stop(handles.camTimer); delete(handles.camTimer);
            end
        end
        handles.camTimer = [];
        try
            if isfield(handles,'vid') && ~isempty(handles.vid) && isvalid(handles.vid)
                stop(handles.vid); delete(handles.vid);
            end
        end
        handles.vid = [];
        guidata(hObject,handles);
    else
        % ---------- Stop serial ----------
        if ~isempty(handles.serialObj) && strcmp(handles.serialObj.Status,'open')
            fclose(handles.serialObj);
        end
    end
end

guidata(hObject,handles);







function menu_connectCOMPort(hObject,eventdata,handles)
% hObject    handle to menu_connectCOMPort (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

portName = get(hObject,'Label');

handles.serialObj = serial(portName,...
                    'BaudRate',460800,...
                    'InputBufferSize',1024,...
                    'Terminator','CR/LF',...
                    'FlowControl','hardware',...
                    'BytesAvailableFcnMode','terminator');

try fopen(handles.serialObj);

catch exception

    warndlg('Could not open COM port. Please use a different available port.')

    fclose(handles.serialObj);
    delete(handles.serialObj);
    handles.serialObj = [];

    guidata(hObject,handles);

    return;

end

fprintf(handles.serialObj,'%s','x');     % enter idle mode
handles.mode = 'idle';
pause(0.2);
fprintf(handles.serialObj,'%s','t0504'); % set box to
pause(0.2);
fprintf(handles.serialObj,'%s','b');     % switch off trigger
pause(0.2);
fprintf(handles.serialObj,'%s','a41');   % set analog mode
pause(0.2);
emptyInputBuffer(handles.serialObj);
fprintf(handles.serialObj,'%s','i');     % acquire current settings
pause(0.2);

set(handles.text_triggerFPS,'BackgroundColor',[1 153/255 153/255]);

info = char(fread(handles.serialObj,handles.serialObj.BytesAvailable,'char')');

emptyInputBuffer(handles.serialObj);
fclose(handles.serialObj);

resolution = info(81:84);
divider    = info(192:193);
triggerFPS = num2str(round(str2num(info(232:237))/10) * 10); %#ok<ST2NM>
outputMode = info(216:217);

set(handles.text_outputMode,'String',outputMode);
set(handles.text_divider,   'String',divider);
set(handles.text_resolution,'String',resolution);
set(handles.text_triggerFPS,'String',triggerFPS);

set(handles.radiobutton_idle,'Value',1);

set(handles.menu_connectTo,               'Enable','off');
set(handles.menu_disconnect,              'Enable','on');
set(handles.menu_parameters,              'Enable','on');
set(handles.menu_info,                    'Enable','on');
set(handles.togglebutton_startAcquisition,'Enable','off');

set(get(handles.uibuttongroup_modes,'Children'),'Enable','on');
set(get(handles.uipanel_parameters, 'Children'),'Enable','on');

guidata(handles.figure1,handles);

% % --- Executes when selected object is changed in uibuttongroup_modes.
% function uibuttongroup_modes_SelectionChangedFcn(hObject, eventdata, handles)
% % hObject    handle to the selected object in uibuttongroup_modes
% % eventdata  reserved - to be defined in a future version of MATLAB
% % handles    structure with handles and user data (see GUIDATA)
%
% if strcmp(handles.serialObj.Status,'open')
%
%     fclose(handles.serialObj);
%
% end
%
% set(handles.serialObj,'BytesAvailableFcn','');
%
% switch get(hObject,'Tag')
%
%     case 'radiobutton_idle'
%
%         set(handles.togglebutton_startAcquisition,'Enable','off');
%
%         handles.mode = 'idle';
%
%         set(handles.serialObj,'InputBufferSize',1024);
%
%         fopen(handles.serialObj);
%         fprintf(handles.serialObj,'%s','x');
%
%         set(handles.menu_parameters,       'Enable','on');
%         set(handles.menu_info,             'Enable','on');
%         set(handles.pushbutton_refreshInfo,'Enable','on');
%         set(handles.pushbutton_triggerOn,  'Enable','on');
%         set(handles.pushbutton_triggerOff, 'Enable','on');
%
%         fcn = '';
%
%     case 'radiobutton_calibration'
%
%         set(handles.pushbutton_refreshInfo,'Enable','off');
%         set(handles.menu_parameters,       'Enable','off');
%         set(handles.menu_info,             'Enable','off');
%         set(handles.pushbutton_triggerOn,  'Enable','off');
%         set(handles.pushbutton_triggerOff, 'Enable','off');
%
%         handles.mode = 'calibration';
%
%         set(handles.serialObj,'InputBufferSize',23);
%
%         fopen(handles.serialObj);
%         fprintf(handles.serialObj,'%s','x');
%         pause(0.2);
%         fprintf(handles.serialObj,'%s','c');
%
%         set(handles.togglebutton_startAcquisition,'Enable','on');
%
%         fcn = {@acqCallback,handles};
%
%     case 'radiobutton_standard'
%
%         set(handles.pushbutton_refreshInfo,'Enable','off');
%         set(handles.menu_parameters,       'Enable','off');
%         set(handles.menu_info,             'Enable','off');
%         set(handles.pushbutton_triggerOn,  'Enable','off');
%         set(handles.pushbutton_triggerOff, 'Enable','off');
%
%         handles.mode = 'standard';
%
%         set(handles.serialObj,'InputBufferSize',23);
%
%         fopen(handles.serialObj);
%         fprintf(handles.serialObj,'%s','x');
%         pause(0.2);
%         fprintf(handles.serialObj,'%s','s');
%
%         set(handles.togglebutton_startAcquisition,'Enable','on');
%
%         fcn = {@acqCallback,handles};
%
%     case 'radiobutton_video'
%
%         set(handles.pushbutton_refreshInfo,'Enable','off');
%         set(handles.menu_parameters,       'Enable','off');
%         set(handles.pushbutton_triggerOn,  'Enable','off');
%         set(handles.menu_info,             'Enable','off');
%         set(handles.pushbutton_triggerOff, 'Enable','off');
%
%         handles.mode = 'video';
%
%         set(handles.serialObj,'InputBufferSize',3605);
%
%         fopen(handles.serialObj);
%         fprintf(handles.serialObj,'%s','x');
%         pause(0.2);
%         fprintf(handles.serialObj,'%s','v');
%
%         set(handles.togglebutton_startAcquisition,'Enable','on');
%
%         fcn = {@vidCallback,handles};
%
%     case 'radiobutton_pcCamera'
%         % disable serial-only controls
%         set(handles.pushbutton_refreshInfo,'Enable','off');
%         set(handles.menu_parameters,      'Enable','off');
%         set(handles.menu_info,            'Enable','off');
%         set(handles.pushbutton_triggerOn, 'Enable','off');
%         set(handles.pushbutton_triggerOff,'Enable','off');
%
%         handles.mode = 'pcCamera';
%
%         % Make sure serial comms are idle
%         if ~isempty(handles.serialObj)
%             if strcmp(handles.serialObj.Status,'open'), fclose(handles.serialObj); end
%             set(handles.serialObj,'BytesAvailableFcn','');
%         end
%
%         resetData(handles);  % reuse your existing helper
%
%         % Enable the Start button
%         set(handles.togglebutton_startAcquisition,'Enable','on');
%
%         fcn = '';  % no serial callback in this mode
%
% end
%
% fclose(handles.serialObj);
%
% resetData(handles);
%
% handles.serialObj.BytesAvailableFcn = fcn;
%
% guidata(hObject,handles);

function uibuttongroup_modes_SelectionChangedFcn(hObject, eventdata, handles)

% Safely quiet any existing serial I/O
if isfield(handles,'serialObj') && ~isempty(handles.serialObj)
    if strcmp(handles.serialObj.Status,'open')
        fclose(handles.serialObj);
    end
    try
        set(handles.serialObj,'BytesAvailableFcn','');  % ok if it exists
    catch
        % ignore if it doesn't support it yet
    end
end

switch get(hObject,'Tag')

    case 'radiobutton_idle'
        set(handles.togglebutton_startAcquisition,'Enable','off');
        handles.mode = 'idle';
        if ~isempty(handles.serialObj)
            set(handles.serialObj,'InputBufferSize',1024);
            fopen(handles.serialObj);
            fprintf(handles.serialObj,'%s','x');
        end
        set(handles.menu_parameters,       'Enable','on');
        set(handles.menu_info,             'Enable','on');
        set(handles.pushbutton_refreshInfo,'Enable','on');
        set(handles.pushbutton_triggerOn,  'Enable','on');
        set(handles.pushbutton_triggerOff, 'Enable','on');
        fcn = '';

    case 'radiobutton_calibration'
        set(handles.pushbutton_refreshInfo,'Enable','off');
        set(handles.menu_parameters,       'Enable','off');
        set(handles.menu_info,             'Enable','off');
        set(handles.pushbutton_triggerOn,  'Enable','off');
        set(handles.pushbutton_triggerOff, 'Enable','off');

        handles.mode = 'calibration';
        if ~isempty(handles.serialObj)
            set(handles.serialObj,'InputBufferSize',23);
            fopen(handles.serialObj); fprintf(handles.serialObj,'%s','x'); pause(0.2);
            fprintf(handles.serialObj,'%s','c');
        end
        set(handles.togglebutton_startAcquisition,'Enable','on');
        fcn = {@acqCallback,handles};

    case 'radiobutton_standard'
        set(handles.pushbutton_refreshInfo,'Enable','off');
        set(handles.menu_parameters,       'Enable','off');
        set(handles.menu_info,             'Enable','off');
        set(handles.pushbutton_triggerOn,  'Enable','off');
        set(handles.pushbutton_triggerOff, 'Enable','off');

        handles.mode = 'standard';
        if ~isempty(handles.serialObj)
            set(handles.serialObj,'InputBufferSize',23);
            fopen(handles.serialObj); fprintf(handles.serialObj,'%s','x'); pause(0.2);
            fprintf(handles.serialObj,'%s','s');
        end
        set(handles.togglebutton_startAcquisition,'Enable','on');
        fcn = {@acqCallback,handles};

    case 'radiobutton_video'
        set(handles.pushbutton_refreshInfo,'Enable','off');
        set(handles.menu_parameters,       'Enable','off');
        set(handles.pushbutton_triggerOn,  'Enable','off');
        set(handles.menu_info,             'Enable','off');
        set(handles.pushbutton_triggerOff, 'Enable','off');

        handles.mode = 'video';
        if ~isempty(handles.serialObj)
            set(handles.serialObj,'InputBufferSize',3605);
            fopen(handles.serialObj); fprintf(handles.serialObj,'%s','x'); pause(0.2);
            fprintf(handles.serialObj,'%s','v');
        end
        set(handles.togglebutton_startAcquisition,'Enable','on');
        fcn = {@vidCallback,handles};

    case 'radiobutton_pcCamera'
        set(handles.pushbutton_refreshInfo,'Enable','off');
        set(handles.menu_parameters,      'Enable','off');
        set(handles.menu_info,            'Enable','off');
        set(handles.pushbutton_triggerOn, 'Enable','off');
        set(handles.pushbutton_triggerOff','Enable','off');

        handles.mode = 'pcCamera';

        % make sure serial is idle (already handled above)
        resetData(handles);
        set(handles.togglebutton_startAcquisition,'Enable','on');
        fcn = '';  % no serial callback
end

% DO NOT unconditionally fclose here.
% Only assign BytesAvailableFcn if we actually have a serial object.
if isfield(handles,'serialObj') && ~isempty(handles.serialObj)
    try
        handles.serialObj.BytesAvailableFcn = fcn;
    catch
        % ignore if not supported
    end
end

guidata(hObject,handles);


% --- Executes when user attempts to close figure1.
function figure1_CloseRequestFcn(hObject, eventdata, handles)
% hObject    handle to figure1 (see GCBO)

% ---- Serial cleanup ----
if isfield(handles,'serialObj') && ~isempty(handles.serialObj)
    try
        if strcmp(handles.serialObj.Status,'open')
            fclose(handles.serialObj);
        end
    end
    try
        if isvalid(handles.serialObj)
            delete(handles.serialObj);
        end
    catch
        % ignore if already deleted
    end
end

% ---- Camera timer cleanup ----
if isfield(handles,'camTimer') && ~isempty(handles.camTimer)
    try
        if isvalid(handles.camTimer)
            stop(handles.camTimer);
            delete(handles.camTimer);
        end
    catch
        % ignore timer race
    end
end

% ---- Webcam object cleanup ----
if isfield(handles,'cam') && ~isempty(handles.cam)
    try
        % 'webcam' objects release on clear of the variable
        clear handles.cam;
    catch
        % ignore
    end
end

% Finally close the figure
delete(hObject);


% % --- Executes when user attempts to close figure1.
% function figure1_CloseRequestFcn(hObject, eventdata, handles)
% % hObject    handle to figure1 (see GCBO)
% % eventdata  reserved - to be defined in a future version of MATLAB
% % handles    structure with handles and user data (see GUIDATA)
%
% % Hint: delete(hObject) closes the figure
%
% if ~isempty(handles.serialObj)
%
%     delete(handles.serialObj);
%
% end
% % Camera cleanup
% try
%     if ~isempty(handles.camTimer) && isvalid(handles.camTimer)
%         stop(handles.camTimer); delete(handles.camTimer);
%     end
% end
%
% try
%     if ~isempty(handles.cam)
%         clear handles.cam;
%     end
% end
%
% delete(hObject);

% --- Executes on button press in pushbutton_refreshInfo.
function pushbutton_refreshInfo_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton_refreshInfo (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

fopen(handles.serialObj);

emptyInputBuffer(handles.serialObj);

fprintf(handles.serialObj,'%s','i');
pause(0.2);

info = char(fread(handles.serialObj,handles.serialObj.BytesAvailable,'char')');

emptyInputBuffer(handles.serialObj);

fclose(handles.serialObj);

resolution = info(81:84);
divider    = info(192:193);
triggerFPS = num2str(round(str2num(info(232:237))/10) * 10); %#ok<ST2NM>
outputMode = info(216:217);

set(handles.text_outputMode,'String',outputMode);
set(handles.text_divider,   'String',divider);
set(handles.text_resolution,'String',resolution);
set(handles.text_triggerFPS,'String',triggerFPS);

guidata(hObject,handles);

% --------------------------------------------------------------------
function menu_resolution10_Callback(hObject, eventdata, handles)
% hObject    handle to menu_resolution10 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

resolutionCallback(handles,1);

% --------------------------------------------------------------------
function menu_resolution20_Callback(hObject, eventdata, handles)
% hObject    handle to menu_resolution20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

resolutionCallback(handles,2);

% --------------------------------------------------------------------
function menu_resolution30_Callback(hObject, eventdata, handles)
% hObject    handle to menu_resolution30 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

resolutionCallback(handles,3);

% --------------------------------------------------------------------
function menu_resolution40_Callback(hObject, eventdata, handles)
% hObject    handle to menu_resolution40 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

resolutionCallback(handles,4);

% --------------------------------------------------------------------
function menu_resolution50_Callback(hObject, eventdata, handles)
% hObject    handle to menu_resolution50 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

resolutionCallback(handles,5)

% --------------------------------------------------------------------
function menu_resolutionMax_Callback(hObject, eventdata, handles)
% hObject    handle to menu_resolutionMax (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

resolutionCallback(handles,6)

% --------------------------------------------------------------------
function menu_divider4_Callback(hObject, eventdata, handles)
% hObject    handle to menu_divider4 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

dividerCallback(handles,4);

% --------------------------------------------------------------------
function menu_divider5_Callback(hObject, eventdata, handles)
% hObject    handle to menu_divider5 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

dividerCallback(handles,1);

% --------------------------------------------------------------------
function menu_divider10_Callback(hObject, eventdata, handles)
% hObject    handle to menu_divider10 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

dividerCallback(handles,2);

% --------------------------------------------------------------------
function menu_divider20_Callback(hObject, eventdata, handles)
% hObject    handle to menu_divider20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

dividerCallback(handles,3);

function dividerCallback(handles,d)

if strcmp(handles.serialObj.Status,'open')

    fclose(handles.serialObj);

end

switch d

    case 1 % Divider 5

        commandDivider = 'd05';

    case 2 % Divider 10

        commandDivider = 'd10';

    case 3 % Divider 20

        commandDivider = 'd20';

    case 4 % Divider 4

        commandDivider = 'd04';

end

fopen(handles.serialObj);

emptyInputBuffer(handles.serialObj);

fprintf(handles.serialObj,'%s',commandDivider);
pause(0.2)
fprintf(handles.serialObj,'%s','i');
pause(0.2);

info = char(fread(handles.serialObj,handles.serialObj.BytesAvailable,'char')');

emptyInputBuffer(handles.serialObj);

fclose(handles.serialObj);

resolution = info(81:84);
divider    = info(192:193);
triggerFPS = num2str(round(str2num(info(232:237))/10) * 10); %#ok<ST2NM>
outputMode = info(216:217);

set(handles.text_outputMode,'String',outputMode);
set(handles.text_divider,   'String',divider);
set(handles.text_resolution,'String',resolution);
set(handles.text_triggerFPS,'String',triggerFPS);

guidata(handles.figure1,handles);

function resolutionCallback(handles,r)

if strcmp(handles.serialObj.Status,'open')

    fclose(handles.serialObj);

end

switch r

    case 1 % Resolution 10

        commandResolution = 'r10';

    case 2 % Resolution 20

        commandResolution = 'r20';

    case 3 % Resolution 30

        commandResolution = 'r30';

    case 4 % Resolution 40

        commandResolution = 'r40';

    case 5 % Resolution 50

        commandResolution = 'r50';

    case 6 % Resolution 56

        commandResolution = 'r56';

end

fopen(handles.serialObj);

emptyInputBuffer(handles.serialObj);

fprintf(handles.serialObj,'%s',commandResolution);
pause(0.2)
fprintf(handles.serialObj,'%s','i');
pause(0.2);

info = char(fread(handles.serialObj,handles.serialObj.BytesAvailable,'char')');

emptyInputBuffer(handles.serialObj);

fclose(handles.serialObj);

resolution = info(81:84);
divider    = info(192:193);
triggerFPS = num2str(round(str2num(info(232:237))/10) * 10); %#ok<ST2NM>
outputMode = info(216:217);

set(handles.text_outputMode,'String',outputMode);
set(handles.text_divider,   'String',divider);
set(handles.text_resolution,'String',resolution);
set(handles.text_triggerFPS,'String',triggerFPS);

guidata(handles.figure1,handles);

% --------------------------------------------------------------------
function changeTrigger(handles,hObject)

maxExposure = [24 23 23 22 21 20 19 18 17 15 14 13];
a = maxExposure(get(hObject,'UserData'));
b = get(handles.menu_exposure,'Children');
c = cell2mat(get(b,'UserData'));

set(b,     'Enable','on');
set(b(c>a),'Enable','off');

d = find(strcmp((get(get(handles.menu_exposure,'Children'),'Checked')),'on'));

if get(b(d),'UserData') > a

    set(b(d),'Checked','off');

    c(c>a) = 0;

    [~,i] = max(c);

    set(b(i),'Checked','on');

end

function applyTriggerExposure(handles)

a = get(handles.menu_triggerFreq,'Children');
b = strcmp((get(a,'Checked')),'on');

c = get(handles.menu_exposure,'Children');
d = strcmp((get(c,'Checked')),'on');

command = ['t',sprintf('%02d',get(a(b),'UserData')),...
               sprintf('%02d',get(c(d),'UserData'))];

if strcmp(handles.serialObj.Status,'closed')

    fopen(handles.serialObj);

end

fprintf(handles.serialObj,'%s',command);

fclose(handles.serialObj);

% --------------------------------------------------------------------
function menu_triggerFreq_Callback(hObject, eventdata, handles)
% hObject    handle to menu_triggerFreq (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_exposure_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_trigger80_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger80 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','80');

% --------------------------------------------------------------------
function menu_trigger100_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger100 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','100');

% --------------------------------------------------------------------
function menu_trigger125_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger125 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','125');

% --------------------------------------------------------------------
function menu_trigger160_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger160 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','160');

% --------------------------------------------------------------------
function menu_trigger200_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger200 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','200');

% --------------------------------------------------------------------
function menu_trigger250_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger250 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','250');

% --------------------------------------------------------------------
function menu_trigger333_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger333 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','333');

% --------------------------------------------------------------------
function menu_trigger400_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger400 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','400');

% --------------------------------------------------------------------
function menu_trigger500_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger500 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','500');

% --------------------------------------------------------------------
function menu_trigger667_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger667 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','667');

% --------------------------------------------------------------------
function menu_trigger800_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger800 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','800');

% --------------------------------------------------------------------
function menu_trigger1000_Callback(hObject, eventdata, handles)
% hObject    handle to menu_trigger1000 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_triggerFreq,'Children'),'Checked','off');
set(hObject,'Checked','on');

changeTrigger(handles,hObject);

applyTriggerExposure(handles);

set(handles.text_triggerFPS,'String','1000');

% --------------------------------------------------------------------
function menu_exposure50_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure50 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure100_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure100 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure150_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure150 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure200_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure200 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure250_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure250 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure300_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure300 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure350_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure350 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure400_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure400 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure450_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure450 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure500_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure500 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure600_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure600 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure700_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure700 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure800_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure800 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure1000_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure1000 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure1250_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure1250 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure1500_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure1500 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure1750_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure1750 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure2000_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure2000 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure2500_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure2500 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure3000_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure3000 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure4000_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure4000 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure5000_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure5000 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure7500_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure7500 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function menu_exposure10000_Callback(hObject, eventdata, handles)
% hObject    handle to menu_exposure10000 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

set(get(handles.menu_exposure,'Children'),'Checked','off');
set(hObject,'Checked','on');

applyTriggerExposure(handles);

% --------------------------------------------------------------------
function resetData(handles)

dataPackage = [{'<no data>'},repmat({repmat(' ',1,21)},1,24)];

set(handles.text_dataStream,'String',dataPackage);
set(handles.text_acquisitionFreq,'UserData',NaN(1,51));

sensorData = NaN(6,handles.numValues);
set(handles.figure1,'UserData',sensorData);

set(handles.velocityX1Line,'YData',sensorData(1,:));
set(handles.velocityY1Line,'YData',sensorData(2,:));
set(handles.quality1Line,  'YData',sensorData(3,:));

set(handles.velocityX2Line,'YData',sensorData(4,:));
set(handles.velocityY2Line,'YData',sensorData(5,:));
set(handles.quality2Line,  'YData',sensorData(6,:));

initBitmap = uint8(ones(30,30)*200);

set(handles.hImage1,'CData',initBitmap);
set(handles.hImage2,'CData',initBitmap);

% --- Executes on button press in pushbutton_triggerOn.
function pushbutton_triggerOn_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton_triggerOn (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

if strcmp(handles.serialObj.Status,'closed')

    fopen(handles.serialObj);

end

fprintf(handles.serialObj,'%s','w');
pause(0.2);
emptyInputBuffer(handles.serialObj);
fprintf(handles.serialObj,'%s','i');
pause(0.2);

info = char(fread(handles.serialObj,handles.serialObj.BytesAvailable,'char')');
triggerFPS = num2str(round(str2num(info(232:237))/10) * 10); %#ok<ST2NM>

set(handles.text_triggerFPS,'String',triggerFPS,...
                            'BackgroundColor',[155/255 1 153/255]);

fclose(handles.serialObj);

% --- Executes on button press in pushbutton_triggerOff.
function pushbutton_triggerOff_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton_triggerOff (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

if strcmp(handles.serialObj.Status,'closed')

    fopen(handles.serialObj);

end

fprintf(handles.serialObj,'%s','b');
pause(0.2);
emptyInputBuffer(handles.serialObj);
fprintf(handles.serialObj,'%s','i');
pause(0.2);

info = char(fread(handles.serialObj,handles.serialObj.BytesAvailable,'char')');
triggerFPS = num2str(round(str2num(info(232:237))/10) * 10); %#ok<ST2NM>

set(handles.text_triggerFPS,'String',triggerFPS,...
                            'BackgroundColor',[1 153/255 153/255]);

fclose(handles.serialObj);

% --------------------------------------------------------------------
function menu_info_Callback(hObject, eventdata, handles)
% hObject    handle to menu_info (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function menu_dumpBtInfo_Callback(hObject, eventdata, handles)
% hObject    handle to menu_dumpBtInfo (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


fopen(handles.serialObj);
pause(0.2);

fprintf(handles.serialObj,'%s','i');
pause(0.2);

char(fread(handles.serialObj,handles.serialObj.BytesAvailable,'char')')

fprintf(handles.serialObj,'%s','x');
pause(0.2);

fclose(handles.serialObj);

function pcCamTick(~,~,hFig)
% TimerFcn for webcam mode. Mirrors your vidCallback behavior.

handles = guidata(hFig);
if isempty(handles) || isempty(handles.cam) || ~isvalid(handles.hImage1)
    return;
end

try
    % 1) Grab a frame and convert to grayscale
    frame = snapshot(handles.cam);          % MxNx3 uint8 (typical)
    if ndims(frame) == 3
        gray = rgb2gray(frame);
    else
        gray = frame;                        % already grayscale
    end

    % 2) Resize to 30x60 so we can split into two 30x30 tiles
    strip = imresize(gray, [30 60], 'bilinear');   % 30 rows, 60 cols

    % 3) Split into two 30x30 images (left/right halves)
    im1 = strip(:, 1:30);
    im2 = strip(:, 31:60);

    % 4) Optional contrast normalization (comment out if you prefer raw)
    % im1 = im2uint8(mat2gray(im1));
    % im2 = im2uint8(mat2gray(im2));

    % 5) Update GUI images (uint8 expected)
    set(handles.hImage1, 'CData', uint8(im1));
    set(handles.hImage2, 'CData', uint8(im2));

    % 6) FPS computation exactly like your vidCallback
    f = get(handles.text_acquisitionFreq,'UserData');   % 1x51 buffer
    f = [f(2:51) toc];
    set(handles.text_acquisitionFreq,'String', ...
        num2str(1./mean(diff(f(end-9:end))), 3), ...
        'UserData', f);

    drawnow limitrate nocallbacks;

catch
    % swallow transient webcam/snapshot hiccups
end

function pcCamTick_IAT(~,~,hFig)
handles = guidata(hFig);
if isempty(handles) || isempty(handles.vid) || ~isvalid(handles.vid) || ~isvalid(handles.hImage1)
    return;
end
try
    % Grab a frame from videoinput
    frame = getsnapshot(handles.vid);   % RGB uint8 if ReturnedColorSpace='rgb'
    gray  = rgb2gray(frame);

    % Resize & split to two 30x30 tiles
    strip = imresize(gray, [30 60], 'bilinear');
    im1 = strip(:, 1:30);
    im2 = strip(:, 31:60);

    set(handles.hImage1, 'CData', uint8(im1));
    set(handles.hImage2, 'CData', uint8(im2));

    % FPS calc (same as before)
    f = get(handles.text_acquisitionFreq,'UserData');
    f = [f(2:51) toc];
    set(handles.text_acquisitionFreq,'String', num2str(1./mean(diff(f(end-9:end))), 3), 'UserData', f);

    drawnow limitrate nocallbacks;
catch
    % ignore transient grabs
end