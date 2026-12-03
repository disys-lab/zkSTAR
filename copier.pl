#Author:Anonymous
#Date:3/11/2018

$argnum=$#ARGV + 1;
if($argnum!=3){
	print "Format is <username>,</path/to/remote/folder>,<machine_name>\n";
	print "example anonuser,~/data/remote_code_repo/,login.cluster.example.edu\n";
	exit;}

printf "Prepare $ARGV[0]\@$ARGV[2]:$ARGV[1]\n";
`rsync -r --exclude-from '.exclude_list.txt' . $ARGV[0]\@$ARGV[2]:$ARGV[1]`;